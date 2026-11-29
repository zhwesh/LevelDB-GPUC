// Rebuilds one .ldb through TableBuilder::AddPreencodedBlock and compares the
// result byte by byte with the input file.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "db/dbformat.h"
#include "leveldb/comparator.h"
#include "leveldb/env.h"
#include "leveldb/options.h"
#include "leveldb/status.h"
#include "leveldb/table_builder.h"
#include "table/block.h"
#include "table/format.h"
#include "leveldb/iterator.h"

namespace {

struct BlockSource {
  std::string raw;    // entry records, restart array, and trailer
  std::string first;  // first internal key
  std::string last;   // last internal key
  uint64_t entries;   // record count
};

bool ReadWholeFile(const std::string& path, std::string* out, std::string* err) {
  leveldb::Env* env = leveldb::Env::Default();
  leveldb::RandomAccessFile* file = nullptr;
  leveldb::Status s = env->NewRandomAccessFile(path, &file);
  if (!s.ok()) {
    *err = s.ToString();
    return false;
  }
  uint64_t size = 0;
  s = env->GetFileSize(path, &size);
  if (s.ok()) {
    out->resize(static_cast<size_t>(size));
    leveldb::Slice slice;
    s = file->Read(0, out->size(), &slice, &(*out)[0]);
    if (s.ok()) {
      if (slice.size() != out->size()) {
        out->resize(slice.size());
      } else if (slice.data() != out->data()) {
        std::memcpy(&(*out)[0], slice.data(), slice.size());
      }
    }
  }
  delete file;
  if (!s.ok()) {
    *err = s.ToString();
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string file_path;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.rfind("--file=", 0) == 0) {
      file_path = arg.substr(7);
    } else {
      std::fprintf(stderr, "usage: preencode_check --file=<path.ldb>\n");
      return 2;
    }
  }
  if (file_path.empty()) {
    std::fprintf(stderr, "usage: preencode_check --file=<path.ldb>\n");
    return 2;
  }

  std::string err;
  std::string raw;
  if (!ReadWholeFile(file_path, &raw, &err)) {
    std::fprintf(stderr, "read %s failed: %s\n", file_path.c_str(), err.c_str());
    return 1;
  }

  leveldb::Env* env = leveldb::Env::Default();
  leveldb::InternalKeyComparator cmp(leveldb::BytewiseComparator());
  leveldb::Options options;
  options.comparator = &cmp;
  options.compression = leveldb::kNoCompression;
  options.filter_policy = nullptr;

  leveldb::RandomAccessFile* file = nullptr;
  leveldb::Status s = env->NewRandomAccessFile(file_path, &file);
  if (!s.ok()) {
    std::fprintf(stderr, "open %s failed: %s\n", file_path.c_str(),
                 s.ToString().c_str());
    return 1;
  }

  leveldb::Footer footer;
  if (raw.size() < leveldb::Footer::kEncodedLength) {
    std::fprintf(stderr, "file too short for a footer\n");
    delete file;
    return 1;
  }
  leveldb::Slice input(raw.data() + raw.size() - leveldb::Footer::kEncodedLength,
                       leveldb::Footer::kEncodedLength);
  s = footer.DecodeFrom(&input);
  if (!s.ok()) {
    std::fprintf(stderr, "footer: %s\n", s.ToString().c_str());
    delete file;
    return 1;
  }

  leveldb::BlockContents index_contents;
  s = leveldb::ReadBlock(file, leveldb::ReadOptions(), footer.index_handle(),
                         &index_contents);
  if (!s.ok()) {
    std::fprintf(stderr, "index block: %s\n", s.ToString().c_str());
    delete file;
    return 1;
  }

  std::vector<BlockSource> blocks;
  {
    leveldb::Block index_block(index_contents);
    leveldb::Iterator* it = index_block.NewIterator(options.comparator);
    for (it->SeekToFirst(); it->Valid(); it->Next()) {
      leveldb::BlockHandle handle;
      leveldb::Slice encoded = it->value();
      s = handle.DecodeFrom(&encoded);
      if (!s.ok()) {
        std::fprintf(stderr, "block handle: %s\n", s.ToString().c_str());
        break;
      }
      leveldb::BlockContents contents;
      s = leveldb::ReadBlock(file, leveldb::ReadOptions(), handle, &contents);
      if (!s.ok()) {
        std::fprintf(stderr, "data block: %s\n", s.ToString().c_str());
        break;
      }
      const size_t raw_size = handle.size() + leveldb::kBlockTrailerSize;
      BlockSource source;
      source.raw.assign(raw.data() + handle.offset(), raw_size);
      leveldb::Block data_block(contents);
      leveldb::Iterator* bi = data_block.NewIterator(options.comparator);
      bi->SeekToFirst();
      if (!bi->Valid()) {
        std::fprintf(stderr, "empty data block at offset %llu\n",
                     static_cast<unsigned long long>(handle.offset()));
        delete bi;
        break;
      }
      source.first = bi->key().ToString();
      source.entries = 0;
      for (; bi->Valid(); bi->Next()) {
        source.last = bi->key().ToString();
        source.entries++;
      }
      delete bi;
      blocks.push_back(source);
    }
    delete it;
  }
  delete file;

  if (!s.ok()) {
    return 1;
  }
  if (blocks.empty()) {
    std::fprintf(stderr, "no data block found in %s\n", file_path.c_str());
    return 1;
  }

  const std::string out_path = file_path + ".rebuilt";
  leveldb::WritableFile* out_file = nullptr;
  s = env->NewWritableFile(out_path, &out_file);
  if (!s.ok()) {
    std::fprintf(stderr, "create %s failed: %s\n", out_path.c_str(),
                 s.ToString().c_str());
    return 1;
  }

  uint64_t total_entries = 0;
  {
    leveldb::TableBuilder builder(options, out_file);
    for (size_t i = 0; i < blocks.size() && s.ok(); ++i) {
      const BlockSource& source = blocks[i];
      s = builder.AddPreencodedBlock(leveldb::Slice(source.raw), source.first,
                                     source.last, source.entries);
      total_entries += source.entries;
    }
    if (s.ok()) {
      s = builder.Finish();
    }
  }
  if (s.ok()) {
    s = out_file->Close();
  }
  delete out_file;
  if (!s.ok()) {
    std::fprintf(stderr, "rebuild failed: %s\n", s.ToString().c_str());
    return 1;
  }

  std::string rebuilt;
  if (!ReadWholeFile(out_path, &rebuilt, &err)) {
    std::fprintf(stderr, "read %s failed: %s\n", out_path.c_str(), err.c_str());
    return 1;
  }
  env->RemoveFile(out_path);

  const bool same = rebuilt.size() == raw.size() &&
                    std::memcmp(rebuilt.data(), raw.data(), raw.size()) == 0;
  std::printf("输入 %s：%zu 个数据块，%llu 条记录，%zu 字节\n", file_path.c_str(),
              blocks.size(), static_cast<unsigned long long>(total_entries),
              raw.size());
  std::printf("重建输出 %zu 字节\n", rebuilt.size());
  std::printf("%s\n", same ? "IDENTICAL" : "MISMATCH");
  if (!same) {
    const size_t limit = raw.size() < rebuilt.size() ? raw.size() : rebuilt.size();
    size_t at = 0;
    while (at < limit && raw[at] == rebuilt[at]) at++;
    std::fprintf(stderr, "first difference at byte %zu\n", at);
    return 1;
  }
  return 0;
}
