// Copyright (c) 2011 The LevelDB Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file. See the AUTHORS file for names of contributors.

#include "db/db_impl.h"

#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "db/builder.h"
#include "db/db_iter.h"
#include "db/dbformat.h"
#include "db/filename.h"
#include "db/log_reader.h"
#include "db/log_writer.h"
#include "db/memtable.h"
#include "db/table_cache.h"
#include "db/version_set.h"
#include "db/write_batch_internal.h"
#ifdef LEVELDB_GPU_COMPACTION
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#endif
#include "leveldb/db.h"
#include "leveldb/env.h"
#include "leveldb/status.h"
#include "leveldb/table.h"
#include "leveldb/table_builder.h"
#include "port/port.h"
#include "table/block.h"
#include "table/merger.h"
#include "table/two_level_iterator.h"
#include "util/coding.h"
#include "util/logging.h"
#include "util/mutexlock.h"

#ifdef LEVELDB_GPU_COMPACTION
#include "cuda/gpu_merge.h"
#include "cuda/sst_encode.h"
#endif

namespace leveldb {

const int kNumNonTableCacheFiles = 10;

// Information kept for every waiting writer
struct DBImpl::Writer {
  explicit Writer(port::Mutex* mu)
      : batch(nullptr), sync(false), done(false), cv(mu) {}

  Status status;
  WriteBatch* batch;
  bool sync;
  bool done;
  port::CondVar cv;
};

struct DBImpl::CompactionState {
  // Files produced by compaction
  struct Output {
    uint64_t number;
    uint64_t file_size;
    InternalKey smallest, largest;
  };

  Output* current_output() { return &outputs[outputs.size() - 1]; }

  CompactionState(Compaction* c, bool use_gpu)
      : compaction(c),
        smallest_snapshot(0),
        outfile(nullptr),
        builder(nullptr),
        total_bytes(0),
        start_micros(0),
        use_gpu(use_gpu) {}

  Compaction* const compaction;

  // Sequence numbers < smallest_snapshot are not significant since we
  // will never have to service a snapshot below smallest_snapshot.
  // Therefore if we have seen a sequence number S <= smallest_snapshot,
  // we can drop all entries for the same key with sequence numbers < S.
  SequenceNumber smallest_snapshot;

  std::vector<Output> outputs;

  // State kept for output being generated
  WritableFile* outfile;
  TableBuilder* builder;

  uint64_t total_bytes;
  uint64_t start_micros;
  bool use_gpu;
};

// Fix user-supplied options to be reasonable
template <class T, class V>
static void ClipToRange(T* ptr, V minvalue, V maxvalue) {
  if (static_cast<V>(*ptr) > maxvalue) *ptr = maxvalue;
  if (static_cast<V>(*ptr) < minvalue) *ptr = minvalue;
}
Options SanitizeOptions(const std::string& dbname,
                        const InternalKeyComparator* icmp,
                        const InternalFilterPolicy* ipolicy,
                        const Options& src) {
  Options result = src;
  result.comparator = icmp;
  result.filter_policy = (src.filter_policy != nullptr) ? ipolicy : nullptr;
  ClipToRange(&result.max_open_files, 64 + kNumNonTableCacheFiles, 50000);
  ClipToRange(&result.write_buffer_size, 64 << 10, 1 << 30);
  ClipToRange(&result.max_file_size, 1 << 20, 1 << 30);
  ClipToRange(&result.block_size, 1 << 10, 4 << 20);
  ClipToRange(&result.compaction_threads, 1, 8);
  if (result.gpu_job_percent < -1) result.gpu_job_percent = -1;
  if (result.gpu_job_percent > 100) result.gpu_job_percent = 100;
  if (result.info_log == nullptr) {
    // Open a log file in the same directory as the db
    src.env->CreateDir(dbname);  // In case it does not exist
    src.env->RenameFile(InfoLogFileName(dbname), OldInfoLogFileName(dbname));
    Status s = src.env->NewLogger(InfoLogFileName(dbname), &result.info_log);
    if (!s.ok()) {
      // No place suitable for logging
      result.info_log = nullptr;
    }
  }
  if (result.block_cache == nullptr) {
    result.block_cache = NewLRUCache(8 << 20);
  }
  return result;
}

static int TableCacheSize(const Options& sanitized_options) {
  // Reserve ten files or so for other uses and give the rest to TableCache.
  return sanitized_options.max_open_files - kNumNonTableCacheFiles;
}

DBImpl::DBImpl(const Options& raw_options, const std::string& dbname)
    : env_(raw_options.env),
      internal_comparator_(raw_options.comparator),
      internal_filter_policy_(raw_options.filter_policy),
      options_(SanitizeOptions(dbname, &internal_comparator_,
                               &internal_filter_policy_, raw_options)),
      owns_info_log_(options_.info_log != raw_options.info_log),
      owns_cache_(options_.block_cache != raw_options.block_cache),
      dbname_(dbname),
      table_cache_(new TableCache(dbname_, options_, TableCacheSize(options_))),
      db_lock_(nullptr),
      shutting_down_(false),
      background_work_finished_signal_(&mutex_),
      mem_(nullptr),
      imm_(nullptr),
      has_imm_(false),
      logfile_(nullptr),
      logfile_number_(0),
      log_(nullptr),
      seed_(0),
      tmp_batch_(new WriteBatch),
      background_compaction_scheduled_(0),
      next_compaction_id_(0),
      gpu_job_sequence_(0),
      active_cpu_compactions_(0),
      active_gpu_compactions_(0),
      compaction_retry_blocked_(false),
      manual_waiting_(false),
      manual_compaction_(nullptr),
      versions_(new VersionSet(dbname_, &options_, table_cache_,
                               &internal_comparator_)) {}

DBImpl::~DBImpl() {
  // Wait for background work to finish.
  mutex_.Lock();
  shutting_down_.store(true, std::memory_order_release);
  while (background_compaction_scheduled_) {
    background_work_finished_signal_.Wait();
  }
  mutex_.Unlock();

  if (db_lock_ != nullptr) {
    env_->UnlockFile(db_lock_);
  }

  delete versions_;
  if (mem_ != nullptr) mem_->Unref();
  if (imm_ != nullptr) imm_->Unref();
  delete tmp_batch_;
  delete log_;
  delete logfile_;
  delete table_cache_;

  if (owns_info_log_) {
    delete options_.info_log;
  }
  if (owns_cache_) {
    delete options_.block_cache;
  }
}

Status DBImpl::NewDB() {
  VersionEdit new_db;
  new_db.SetComparatorName(user_comparator()->Name());
  new_db.SetLogNumber(0);
  new_db.SetNextFile(2);
  new_db.SetLastSequence(0);

  const std::string manifest = DescriptorFileName(dbname_, 1);
  WritableFile* file;
  Status s = env_->NewWritableFile(manifest, &file);
  if (!s.ok()) {
    return s;
  }
  {
    log::Writer log(file);
    std::string record;
    new_db.EncodeTo(&record);
    s = log.AddRecord(record);
    if (s.ok()) {
      s = file->Sync();
    }
    if (s.ok()) {
      s = file->Close();
    }
  }
  delete file;
  if (s.ok()) {
    // Make "CURRENT" file that points to the new manifest file.
    s = SetCurrentFile(env_, dbname_, 1);
  } else {
    env_->RemoveFile(manifest);
  }
  return s;
}

void DBImpl::MaybeIgnoreError(Status* s) const {
  if (s->ok() || options_.paranoid_checks) {
    // No change needed
  } else {
    Log(options_.info_log, "Ignoring error %s", s->ToString().c_str());
    *s = Status::OK();
  }
}

void DBImpl::RemoveObsoleteFiles() {
  mutex_.AssertHeld();

  // A running compaction still reads files that may have become obsolete in
  // the current version, so defer collection until the last one finishes.
  if (!active_compaction_ranges_.empty()) {
    return;
  }

  if (!bg_error_.ok()) {
    // After a background error, we don't know whether a new version may
    // or may not have been committed, so we cannot safely garbage collect.
    return;
  }

  // Make a set of all of the live files
  std::set<uint64_t> live = pending_outputs_;
  versions_->AddLiveFiles(&live);

  std::vector<std::string> filenames;
  env_->GetChildren(dbname_, &filenames);  // Ignoring errors on purpose
  uint64_t number;
  FileType type;
  std::vector<std::string> files_to_delete;
  for (std::string& filename : filenames) {
    if (ParseFileName(filename, &number, &type)) {
      bool keep = true;
      switch (type) {
        case kLogFile:
          keep = ((number >= versions_->LogNumber()) ||
                  (number == versions_->PrevLogNumber()));
          break;
        case kDescriptorFile:
          // Keep my manifest file, and any newer incarnations'
          // (in case there is a race that allows other incarnations)
          keep = (number >= versions_->ManifestFileNumber());
          break;
        case kTableFile:
          keep = (live.find(number) != live.end());
          break;
        case kTempFile:
          // Any temp files that are currently being written to must
          // be recorded in pending_outputs_, which is inserted into "live"
          keep = (live.find(number) != live.end());
          break;
        case kCurrentFile:
        case kDBLockFile:
        case kInfoLogFile:
          keep = true;
          break;
      }

      if (!keep) {
        files_to_delete.push_back(std::move(filename));
        if (type == kTableFile) {
          table_cache_->Evict(number);
        }
        Log(options_.info_log, "Delete type=%d #%lld\n", static_cast<int>(type),
            static_cast<unsigned long long>(number));
      }
    }
  }

  // While deleting all files unblock other threads. All files being deleted
  // have unique names which will not collide with newly created files and
  // are therefore safe to delete while allowing other threads to proceed.
  mutex_.Unlock();
  for (const std::string& filename : files_to_delete) {
    env_->RemoveFile(dbname_ + "/" + filename);
  }
  mutex_.Lock();
}

Status DBImpl::Recover(VersionEdit* edit, bool* save_manifest) {
  mutex_.AssertHeld();

  // Ignore error from CreateDir since the creation of the DB is
  // committed only when the descriptor is created, and this directory
  // may already exist from a previous failed creation attempt.
  env_->CreateDir(dbname_);
  assert(db_lock_ == nullptr);
  Status s = env_->LockFile(LockFileName(dbname_), &db_lock_);
  if (!s.ok()) {
    return s;
  }

  if (!env_->FileExists(CurrentFileName(dbname_))) {
    if (options_.create_if_missing) {
      Log(options_.info_log, "Creating DB %s since it was missing.",
          dbname_.c_str());
      s = NewDB();
      if (!s.ok()) {
        return s;
      }
    } else {
      return Status::InvalidArgument(
          dbname_, "does not exist (create_if_missing is false)");
    }
  } else {
    if (options_.error_if_exists) {
      return Status::InvalidArgument(dbname_,
                                     "exists (error_if_exists is true)");
    }
  }

  s = versions_->Recover(save_manifest);
  if (!s.ok()) {
    return s;
  }
  SequenceNumber max_sequence(0);

  // Recover from all newer log files than the ones named in the
  // descriptor (new log files may have been added by the previous
  // incarnation without registering them in the descriptor).
  //
  // Note that PrevLogNumber() is no longer used, but we pay
  // attention to it in case we are recovering a database
  // produced by an older version of leveldb.
  const uint64_t min_log = versions_->LogNumber();
  const uint64_t prev_log = versions_->PrevLogNumber();
  std::vector<std::string> filenames;
  s = env_->GetChildren(dbname_, &filenames);
  if (!s.ok()) {
    return s;
  }
  std::set<uint64_t> expected;
  versions_->AddLiveFiles(&expected);
  uint64_t number;
  FileType type;
  std::vector<uint64_t> logs;
  for (size_t i = 0; i < filenames.size(); i++) {
    if (ParseFileName(filenames[i], &number, &type)) {
      expected.erase(number);
      if (type == kLogFile && ((number >= min_log) || (number == prev_log)))
        logs.push_back(number);
    }
  }
  if (!expected.empty()) {
    char buf[50];
    std::snprintf(buf, sizeof(buf), "%d missing files; e.g.",
                  static_cast<int>(expected.size()));
    return Status::Corruption(buf, TableFileName(dbname_, *(expected.begin())));
  }

  // Recover in the order in which the logs were generated
  std::sort(logs.begin(), logs.end());
  for (size_t i = 0; i < logs.size(); i++) {
    s = RecoverLogFile(logs[i], (i == logs.size() - 1), save_manifest, edit,
                       &max_sequence);
    if (!s.ok()) {
      return s;
    }

    // The previous incarnation may not have written any MANIFEST
    // records after allocating this log number.  So we manually
    // update the file number allocation counter in VersionSet.
    versions_->MarkFileNumberUsed(logs[i]);
  }

  if (versions_->LastSequence() < max_sequence) {
    versions_->SetLastSequence(max_sequence);
  }

  return Status::OK();
}

Status DBImpl::RecoverLogFile(uint64_t log_number, bool last_log,
                              bool* save_manifest, VersionEdit* edit,
                              SequenceNumber* max_sequence) {
  struct LogReporter : public log::Reader::Reporter {
    Env* env;
    Logger* info_log;
    const char* fname;
    Status* status;  // null if options_.paranoid_checks==false
    void Corruption(size_t bytes, const Status& s) override {
      Log(info_log, "%s%s: dropping %d bytes; %s",
          (this->status == nullptr ? "(ignoring error) " : ""), fname,
          static_cast<int>(bytes), s.ToString().c_str());
      if (this->status != nullptr && this->status->ok()) *this->status = s;
    }
  };

  mutex_.AssertHeld();

  // Open the log file
  std::string fname = LogFileName(dbname_, log_number);
  SequentialFile* file;
  Status status = env_->NewSequentialFile(fname, &file);
  if (!status.ok()) {
    MaybeIgnoreError(&status);
    return status;
  }

  // Create the log reader.
  LogReporter reporter;
  reporter.env = env_;
  reporter.info_log = options_.info_log;
  reporter.fname = fname.c_str();
  reporter.status = (options_.paranoid_checks ? &status : nullptr);
  // We intentionally make log::Reader do checksumming even if
  // paranoid_checks==false so that corruptions cause entire commits
  // to be skipped instead of propagating bad information (like overly
  // large sequence numbers).
  log::Reader reader(file, &reporter, true /*checksum*/, 0 /*initial_offset*/);
  Log(options_.info_log, "Recovering log #%llu",
      (unsigned long long)log_number);

  // Read all the records and add to a memtable
  std::string scratch;
  Slice record;
  WriteBatch batch;
  int compactions = 0;
  MemTable* mem = nullptr;
  while (reader.ReadRecord(&record, &scratch) && status.ok()) {
    if (record.size() < 12) {
      reporter.Corruption(record.size(),
                          Status::Corruption("log record too small"));
      continue;
    }
    WriteBatchInternal::SetContents(&batch, record);

    if (mem == nullptr) {
      mem = new MemTable(internal_comparator_);
      mem->Ref();
    }
    status = WriteBatchInternal::InsertInto(&batch, mem);
    MaybeIgnoreError(&status);
    if (!status.ok()) {
      break;
    }
    const SequenceNumber last_seq = WriteBatchInternal::Sequence(&batch) +
                                    WriteBatchInternal::Count(&batch) - 1;
    if (last_seq > *max_sequence) {
      *max_sequence = last_seq;
    }

    if (mem->ApproximateMemoryUsage() > options_.write_buffer_size) {
      compactions++;
      *save_manifest = true;
      status = WriteLevel0Table(mem, edit, nullptr);
      mem->Unref();
      mem = nullptr;
      if (!status.ok()) {
        // Reflect errors immediately so that conditions like full
        // file-systems cause the DB::Open() to fail.
        break;
      }
    }
  }

  delete file;

  // See if we should keep reusing the last log file.
  if (status.ok() && options_.reuse_logs && last_log && compactions == 0) {
    assert(logfile_ == nullptr);
    assert(log_ == nullptr);
    assert(mem_ == nullptr);
    uint64_t lfile_size;
    if (env_->GetFileSize(fname, &lfile_size).ok() &&
        env_->NewAppendableFile(fname, &logfile_).ok()) {
      Log(options_.info_log, "Reusing old log %s \n", fname.c_str());
      log_ = new log::Writer(logfile_, lfile_size);
      logfile_number_ = log_number;
      if (mem != nullptr) {
        mem_ = mem;
        mem = nullptr;
      } else {
        // mem can be nullptr if lognum exists but was empty.
        mem_ = new MemTable(internal_comparator_);
        mem_->Ref();
      }
    }
  }

  if (mem != nullptr) {
    // mem did not get reused; compact it.
    if (status.ok()) {
      *save_manifest = true;
      status = WriteLevel0Table(mem, edit, nullptr);
    }
    mem->Unref();
  }

  return status;
}

Status DBImpl::WriteLevel0Table(MemTable* mem, VersionEdit* edit, Version* base,
                                uint64_t* table_number) {
  mutex_.AssertHeld();
  const uint64_t start_micros = env_->NowMicros();
  FileMetaData meta;
  meta.number = versions_->NewFileNumber();
  pending_outputs_.insert(meta.number);
  Iterator* iter = mem->NewIterator();
  Log(options_.info_log, "Level-0 table #%llu: started",
      (unsigned long long)meta.number);

  Status s;
  {
    mutex_.Unlock();
    s = BuildTable(dbname_, env_, options_, table_cache_, iter, &meta);
    mutex_.Lock();
  }

  Log(options_.info_log, "Level-0 table #%llu: %lld bytes %s",
      (unsigned long long)meta.number, (unsigned long long)meta.file_size,
      s.ToString().c_str());
  delete iter;
  if (table_number != nullptr) {
    // The caller installs the edit after this function returns. Keep the file
    // pending until then so a concurrent collector cannot delete it.
    *table_number = meta.number;
  } else {
    pending_outputs_.erase(meta.number);
  }

  // Note that if file_size is zero, the file has been deleted and
  // should not be added to the manifest.
  int level = 0;
  if (s.ok() && meta.file_size > 0) {
    const Slice min_user_key = meta.smallest.user_key();
    const Slice max_user_key = meta.largest.user_key();
    if (base != nullptr) {
      level = base->PickLevelForMemTableOutput(min_user_key, max_user_key);
    }
    edit->AddFile(level, meta.number, meta.file_size, meta.smallest,
                  meta.largest);
  }

  CompactionStats stats;
  stats.micros = env_->NowMicros() - start_micros;
  stats.bytes_written = meta.file_size;
  stats_[level].Add(stats);
  return s;
}

void DBImpl::CompactMemTable() {
  mutex_.AssertHeld();
  assert(imm_ != nullptr);
  if (compacting_mem_) {
    return;
  }
  compacting_mem_ = true;

  // Save the contents of the memtable as a new Table
  VersionEdit edit;
  Version* base = versions_->current();
  base->Ref();
  uint64_t table_number = 0;
  Status s = WriteLevel0Table(imm_, &edit, base, &table_number);
  base->Unref();

  if (s.ok() && shutting_down_.load(std::memory_order_acquire)) {
    s = Status::IOError("Deleting DB during memtable compaction");
  }

  // Replace immutable memtable with the generated Table
  if (s.ok()) {
    edit.SetPrevLogNumber(0);
    edit.SetLogNumber(logfile_number_);  // Earlier logs no longer needed
    s = versions_->LogAndApply(&edit, &mutex_);
  }
  if (table_number != 0) {
    pending_outputs_.erase(table_number);
  }

  if (s.ok()) {
    // Commit to the new state
    imm_->Unref();
    imm_ = nullptr;
    has_imm_.store(false, std::memory_order_release);
    compacting_mem_ = false;
    RemoveObsoleteFiles();
  } else {
    compacting_mem_ = false;
    RecordBackgroundError(s);
  }
}

void DBImpl::CompactRange(const Slice* begin, const Slice* end) {
  int max_level_with_files = 1;
  {
    MutexLock l(&mutex_);
    Version* base = versions_->current();
    for (int level = 1; level < config::kNumLevels; level++) {
      if (base->OverlapInLevel(level, begin, end)) {
        max_level_with_files = level;
      }
    }
  }
  TEST_CompactMemTable();  // TODO(sanjay): Skip if memtable does not overlap
  for (int level = 0; level < max_level_with_files; level++) {
    TEST_CompactRange(level, begin, end);
  }
}

void DBImpl::TEST_CompactRange(int level, const Slice* begin,
                               const Slice* end) {
  assert(level >= 0);
  assert(level + 1 < config::kNumLevels);

  InternalKey begin_storage, end_storage;

  ManualCompaction manual;
  manual.level = level;
  manual.done = false;
  if (begin == nullptr) {
    manual.begin = nullptr;
  } else {
    begin_storage = InternalKey(*begin, kMaxSequenceNumber, kValueTypeForSeek);
    manual.begin = &begin_storage;
  }
  if (end == nullptr) {
    manual.end = nullptr;
  } else {
    end_storage = InternalKey(*end, 0, static_cast<ValueType>(0));
    manual.end = &end_storage;
  }

  MutexLock l(&mutex_);
  while (!manual.done && !shutting_down_.load(std::memory_order_acquire) &&
         bg_error_.ok()) {
    if (manual_compaction_ == nullptr) {
      // Wait for the worker pool to drain before taking exclusive ownership.
      manual_waiting_ = true;
      while (background_compaction_scheduled_ > 0 &&
             !shutting_down_.load(std::memory_order_acquire) &&
             bg_error_.ok()) {
        background_work_finished_signal_.Wait();
      }
      manual_waiting_ = false;
      if (manual_compaction_ == nullptr && bg_error_.ok() &&
          !shutting_down_.load(std::memory_order_acquire)) {
        manual_compaction_ = &manual;
        MaybeScheduleCompaction();
      }
    } else {  // Running either my compaction or another compaction.
      background_work_finished_signal_.Wait();
    }
  }
  // Finish current background compaction in the case where
  // `background_work_finished_signal_` was signalled due to an error.
  while (background_compaction_scheduled_) {
    background_work_finished_signal_.Wait();
  }
  if (manual_compaction_ == &manual) {
    // Cancel my manual compaction since we aborted early for some reason.
    manual_compaction_ = nullptr;
  }
}

Status DBImpl::TEST_CompactMemTable() {
  // nullptr batch means just wait for earlier writes to be done
  Status s = Write(WriteOptions(), nullptr);
  if (s.ok()) {
    // Wait until the compaction completes
    MutexLock l(&mutex_);
    while (imm_ != nullptr && bg_error_.ok()) {
      background_work_finished_signal_.Wait();
    }
    if (imm_ != nullptr) {
      s = bg_error_;
    }
  }
  return s;
}

void DBImpl::RecordBackgroundError(const Status& s) {
  mutex_.AssertHeld();
  if (bg_error_.ok()) {
    bg_error_ = s;
    background_work_finished_signal_.SignalAll();
  }
}

void DBImpl::MaybeScheduleCompaction() {
  mutex_.AssertHeld();
  if (manual_waiting_) {
    // A manual compaction is waiting for the current workers to drain.
    return;
  } else if (shutting_down_.load(std::memory_order_acquire)) {
    // DB is being deleted; no more background compactions
  } else if (!bg_error_.ok()) {
    // Already got an error; no more changes
  } else if (imm_ != nullptr) {
    // Memtable compaction has priority. Allow one extra worker so a write
    // stall does not wait for a GPU job that is already serialized on the
    // device lock.
    if (background_compaction_scheduled_ <= options_.compaction_threads) {
      ++background_compaction_scheduled_;
      env_->StartThread(&DBImpl::BGWork, this);
    }
  } else if (manual_compaction_ != nullptr) {
    if (background_compaction_scheduled_ == 0) {
      ++background_compaction_scheduled_;
      env_->StartThread(&DBImpl::BGWork, this);
    }
  } else if (compaction_retry_blocked_) {
    // The last pick overlapped a running compaction. Wait for it to finish.
  } else if (versions_->NeedsCompaction()) {
    const int limit = options_.compaction_threads;
    while (background_compaction_scheduled_ < limit) {
      ++background_compaction_scheduled_;
      env_->StartThread(&DBImpl::BGWork, this);
    }
  }
}

void DBImpl::BGWork(void* db) {
  reinterpret_cast<DBImpl*>(db)->BackgroundCall();
}

void DBImpl::BackgroundCall() {
  MutexLock l(&mutex_);
  assert(background_compaction_scheduled_ > 0);
  if (shutting_down_.load(std::memory_order_acquire)) {
    // No more background work when shutting down.
  } else if (!bg_error_.ok()) {
    // No more background work after a background error.
  } else if (imm_ != nullptr) {
    CompactMemTable();
  } else {
    BackgroundCompaction();
  }

  --background_compaction_scheduled_;

  // Previous compaction may have produced too many files in a level,
  // so reschedule another compaction if needed.
  MaybeScheduleCompaction();
  background_work_finished_signal_.SignalAll();
}

bool DBImpl::CompactionUserRange(Compaction* c, std::string* begin,
                                 std::string* end) const {
  bool found = false;
  const Comparator* cmp = user_comparator();
  for (int which = 0; which < 2; ++which) {
    for (int i = 0; i < c->num_input_files(which); ++i) {
      FileMetaData* f = c->input(which, i);
      Slice smallest = f->smallest.user_key();
      Slice largest = f->largest.user_key();
      if (!found || cmp->Compare(smallest, *begin) < 0) {
        *begin = smallest.ToString();
      }
      if (!found || cmp->Compare(largest, *end) > 0) {
        *end = largest.ToString();
      }
      found = true;
    }
  }
  return found;
}

bool DBImpl::RegisterCompactionRange(Compaction* c, uint64_t* id) {
  mutex_.AssertHeld();
  std::string begin;
  std::string end;
  if (!CompactionUserRange(c, &begin, &end)) {
    return false;
  }
  const Comparator* cmp = user_comparator();
  for (const ActiveCompactionRange& active : active_compaction_ranges_) {
    const bool before = cmp->Compare(end, active.begin) < 0;
    const bool after = cmp->Compare(active.end, begin) < 0;
    if (!before && !after) {
      return false;
    }
  }
  ActiveCompactionRange range;
  range.id = next_compaction_id_++;
  range.begin = begin;
  range.end = end;
  *id = range.id;
  active_compaction_ranges_.push_back(std::move(range));
  return true;
}

namespace {

// Job-level cost model for backend selection. PredictCpuMicros and
// PredictGpuMicros estimate the wall time of one compaction in microseconds
// from two job features: total input bytes and the estimated record count.
// The constants are derived in test/cost_model.py from the measured corpus:
// the per-record terms come from the P0 merge microbenchmarks, the byte terms
// from the measured DMA copy bandwidth (12 GB/s), the async host write
// throughput and the full-compaction runs of docs/experiments.md sections
// 44/49. The prediction is used only to rank the two backends for the same
// job, not as an absolute latency forecast; after every GPU compaction the
// ratio actual/predicted folds into gpu_ema so the model tracks machine-state
// drift. The average record size is an EMA over the same feedback, which
// makes the prediction sensitive to the value size without reading any file.
struct GpuCostModel {
  std::atomic<double> avg_record_bytes{124.0};  // input bytes / records
  std::atomic<double> gpu_ema{1.0};             // online correction
};
GpuCostModel g_cost;

// Model constants fitted offline by least squares over the 2026-11-29
// measurement campaign: 99 CPU jobs and 108 GPU jobs from three corpora
// (100 B x 2M, 256 B x 1M, 1 KB x 500k), see test/cost_model.py for the
// residual table. The fit form is ms = a + b * records/1000 + c * MB with
// corpus-true record counts; both backends are dominated by the byte term,
// and the per-record terms are nearly zero.
constexpr double kCpuFixedMs = 27.1;     // fitted intercept
constexpr double kCpuUsPerRecord = 0.015;  // fitted per-record slope
constexpr double kCpuMsPerMB = 1.83;     // fitted per-MB slope
constexpr double kGpuFixedMs = 11.8;     // fitted intercept
constexpr double kGpuUsPerRecord = 0.01; // merge kernels + device encode
constexpr double kGpuMsPerMB = 1.04;     // H2D + D2H + async write, fitted

uint64_t PredictCpuMicros(uint64_t bytes, uint64_t records) {
  return static_cast<uint64_t>(
      kCpuFixedMs * 1000.0 +
      kCpuUsPerRecord * static_cast<double>(records) +
      kCpuMsPerMB * (static_cast<double>(bytes) / (1024.0 * 1024.0)) * 1000.0);
}

uint64_t PredictGpuMicros(uint64_t bytes, uint64_t records) {
  const double ms = (kGpuFixedMs +
                     kGpuUsPerRecord * (static_cast<double>(records) / 1000.0) +
                     kGpuMsPerMB * (static_cast<double>(bytes) /
                                    (1024.0 * 1024.0))) *
                    g_cost.gpu_ema.load();
  return static_cast<uint64_t>(ms * 1000.0);
}

// Estimated record count of a compaction without touching the input files:
// the input bytes divided by the running average record size.
uint64_t EstimateInputRecords(uint64_t bytes) {
  return static_cast<uint64_t>(static_cast<double>(bytes) /
                               std::max<double>(1.0, g_cost.avg_record_bytes.load()));
}

}  // namespace

uint64_t DBImpl::CompactionInputBytes(Compaction* c) const {
  uint64_t bytes = 0;
  for (int which = 0; which < 2; ++which) {
    for (int i = 0; i < c->num_input_files(which); ++i) {
      bytes += c->input(which, i)->file_size;
    }
  }
  return bytes;
}

bool DBImpl::CompactionRangeIsFree(Compaction* c) const {
  std::string begin, end;
  if (!CompactionUserRange(c, &begin, &end)) {
    return false;
  }
  // The active ranges were registered with the user comparator in
  // RegisterCompactionRange; compare with the same comparator so that a
  // non-bytewise comparator cannot make the two checks disagree.
  const Comparator* cmp = user_comparator();
  for (const ActiveCompactionRange& range : active_compaction_ranges_) {
    const bool before = cmp->Compare(end, range.begin) < 0;
    const bool after = cmp->Compare(range.end, begin) < 0;
    if (!before && !after) {
      return false;
    }
  }
  return true;
}

bool DBImpl::ChooseGpuBackend(Compaction* c) {
  mutex_.AssertHeld();
#ifdef LEVELDB_GPU_COMPACTION
  if (options_.compaction_backend != kCompactionGPU || gpu_merge::GpuFailed()) {
    return false;
  }
  const uint64_t bytes = CompactionInputBytes(c);
  // Capacity guard: do not start a GPU job when the device is nearly full.
  // DeviceFreeMemory() returns 0 when the query fails; treat that as unknown
  // rather than unavailable so a transient query failure does not force every
  // compaction onto the CPU.
  const size_t free_bytes = gpu_merge::DeviceFreeMemory();
  if (free_bytes != 0 && free_bytes < (256ull << 20)) {
    return false;
  }
  // Default: the legacy fixed-threshold behaviour. LEVELDB_GPU_MODEL_SCHED=1
  // opts into the fitted cost model, which picks whichever backend is
  // predicted faster; a GPU job can split its input with PlanRanges(), so the
  // whole-job memory estimate is not a decision criterion there.
  if (std::getenv("LEVELDB_GPU_MODEL_SCHED") == nullptr ||
      std::getenv("LEVELDB_GPU_MODEL_SCHED")[0] != '1') {
    return bytes >= std::max<uint64_t>(1, options_.gpu_compaction_min_bytes);
  }
  const uint64_t records = EstimateInputRecords(bytes);
  return PredictGpuMicros(bytes, records) < PredictCpuMicros(bytes, records);
#else
  (void)c;
  return false;
#endif
}

void DBImpl::UnregisterCompactionRange(uint64_t id) {
  mutex_.AssertHeld();
  for (size_t i = 0; i < active_compaction_ranges_.size(); ++i) {
    if (active_compaction_ranges_[i].id == id) {
      active_compaction_ranges_.erase(active_compaction_ranges_.begin() + i);
      break;
    }
  }
  if (active_compaction_ranges_.empty()) {
    compaction_retry_blocked_ = false;
  }
}

void DBImpl::BackgroundCompaction() {
  mutex_.AssertHeld();

  if (imm_ != nullptr) {
    CompactMemTable();
    return;
  }

  Compaction* c;
  bool is_manual = (manual_compaction_ != nullptr);
  InternalKey manual_end;
  if (is_manual) {
    ManualCompaction* m = manual_compaction_;
    c = versions_->CompactRange(m->level, m->begin, m->end);
    m->done = (c == nullptr);
    if (c != nullptr) {
      manual_end = c->input(0, c->num_input_files(0) - 1)->largest;
    }
    Log(options_.info_log,
        "Manual compaction at level-%d from %s .. %s; will stop at %s\n",
        m->level, (m->begin ? m->begin->DebugString().c_str() : "(begin)"),
        (m->end ? m->end->DebugString().c_str() : "(end)"),
        (m->done ? "(end)" : manual_end.DebugString().c_str()));
  } else {
    const int max_cpu = std::max(1, options_.compaction_threads - 1);
    c = versions_->PickCompaction([this, max_cpu](Compaction* candidate) {
      // PickCompaction runs under mutex_ (BackgroundCompaction holds it).
      mutex_.AssertHeld();
      if (!CompactionRangeIsFree(candidate)) {
        return false;
      }
      if (options_.gpu_job_percent < 0 && active_gpu_compactions_ > 0) {
        // Do not occupy a second worker with a GPU job that can only wait on
        // the device lock. While a GPU job runs, only jobs that the scheduler
        // would keep on the CPU are eligible here; a GPU-bound job would just
        // become the compaction tail. The legacy scheduler keeps jobs below
        // the byte threshold; LEVELDB_GPU_MODEL_SCHED=1 switches the divider
        // to the cost-model comparison.
        const uint64_t bytes = CompactionInputBytes(candidate);
        const bool cpu_side =
            (std::getenv("LEVELDB_GPU_MODEL_SCHED") != nullptr &&
             std::getenv("LEVELDB_GPU_MODEL_SCHED")[0] == '1')
                ? (PredictGpuMicros(bytes, EstimateInputRecords(bytes)) >=
                   PredictCpuMicros(bytes, EstimateInputRecords(bytes)))
                : (bytes < std::max<uint64_t>(
                               1, options_.gpu_compaction_min_bytes));
        return cpu_side && active_cpu_compactions_ < max_cpu;
      }
      return true;
    });
  }

  uint64_t range_id = 0;
  if (c != nullptr && !is_manual) {
    if (!RegisterCompactionRange(c, &range_id)) {
      // Another worker owns an overlapping key range. Retry after it ends.
      compaction_retry_blocked_ = true;
      delete c;
      return;
    }
  }

  if (c == nullptr) {
    // A worker may have deferred because every candidate overlapped a
    // running compaction; wait for that range to be released.
    if (!is_manual && versions_->NeedsCompaction()) {
      compaction_retry_blocked_ = true;
    }
  } else if (!is_manual && c->IsTrivialMove()) {
    // Move file to next level
    assert(c->num_input_files(0) == 1);
    FileMetaData* f = c->input(0, 0);
    c->edit()->RemoveFile(c->level(), f->number);
    c->edit()->AddFile(c->level() + 1, f->number, f->file_size, f->smallest,
                       f->largest);
    Status status = versions_->LogAndApply(c->edit(), &mutex_);
    if (!status.ok()) {
      RecordBackgroundError(status);
    }
    VersionSet::LevelSummaryStorage tmp;
    Log(options_.info_log, "Moved #%lld to level-%d %lld bytes %s: %s\n",
        static_cast<unsigned long long>(f->number), c->level() + 1,
        static_cast<unsigned long long>(f->file_size),
        status.ToString().c_str(), versions_->LevelSummary(&tmp));
    if (!is_manual) {
      UnregisterCompactionRange(range_id);
      RemoveObsoleteFiles();
    }
  } else {
    const uint64_t input_bytes = CompactionInputBytes(c);
    bool use_gpu = false;
    if (options_.compaction_backend == kCompactionGPU) {
      if (is_manual) {
        use_gpu = true;
      } else if (options_.gpu_job_percent >= 0) {
        if (options_.gpu_job_percent >= 100) {
          use_gpu = true;
        } else if (options_.gpu_job_percent > 0) {
          use_gpu = (gpu_job_sequence_++ % 100) <
                    static_cast<uint64_t>(options_.gpu_job_percent);
        }
      } else {
        use_gpu = ChooseGpuBackend(c);
      }
    }
    if (options_.compaction_backend == kCompactionGPU) {
      const uint64_t rec_est = EstimateInputRecords(input_bytes);
      Log(options_.info_log,
          "Compaction backend: %s, input bytes: %llu, predicted cpu: %llu us, "
          "predicted gpu: %llu us, active cpu: %d, gpu: %d\n",
          use_gpu ? "gpu" : "cpu",
          static_cast<unsigned long long>(input_bytes),
          static_cast<unsigned long long>(PredictCpuMicros(input_bytes, rec_est)),
          static_cast<unsigned long long>(PredictGpuMicros(input_bytes, rec_est)),
          active_cpu_compactions_, active_gpu_compactions_);
    }
    if (use_gpu) {
      ++active_gpu_compactions_;
    } else {
      ++active_cpu_compactions_;
    }
    CompactionState* compact = new CompactionState(c, use_gpu);
    compact->start_micros = env_->NowMicros();
    Status status = DoCompactionWork(compact);
    if (use_gpu) {
      --active_gpu_compactions_;
    } else {
      --active_cpu_compactions_;
    }
    if (!status.ok()) {
      RecordBackgroundError(status);
    }
    CleanupCompaction(compact);
    c->ReleaseInputs();
    if (!is_manual) {
      UnregisterCompactionRange(range_id);
    }
    RemoveObsoleteFiles();
  }
  delete c;

  if (is_manual) {
    ManualCompaction* m = manual_compaction_;
    if (m != nullptr) {
      if (!bg_error_.ok()) {
        m->done = true;
      }
      if (!m->done) {
        // We only compacted part of the requested range. Update *m to the
        // range that is left to be compacted.
        m->tmp_storage = manual_end;
        m->begin = &m->tmp_storage;
      }
      manual_compaction_ = nullptr;
    }
  }
}
void DBImpl::CleanupCompaction(CompactionState* compact) {
  mutex_.AssertHeld();
  if (compact->builder != nullptr) {
    // May happen if we get a shutdown call in the middle of compaction
    compact->builder->Abandon();
    delete compact->builder;
  } else {
    assert(compact->outfile == nullptr);
  }
  delete compact->outfile;
  for (size_t i = 0; i < compact->outputs.size(); i++) {
    const CompactionState::Output& out = compact->outputs[i];
    pending_outputs_.erase(out.number);
  }
  delete compact;
}

Status DBImpl::OpenCompactionOutputFile(CompactionState* compact) {
  assert(compact != nullptr);
  assert(compact->builder == nullptr);
  uint64_t file_number;
  {
    mutex_.Lock();
    file_number = versions_->NewFileNumber();
    pending_outputs_.insert(file_number);
    CompactionState::Output out;
    out.number = file_number;
    out.smallest.Clear();
    out.largest.Clear();
    compact->outputs.push_back(out);
    mutex_.Unlock();
  }

  // Make the output file
  std::string fname = TableFileName(dbname_, file_number);
  Status s = env_->NewWritableFile(fname, &compact->outfile);
  if (s.ok()) {
    compact->builder = new TableBuilder(options_, compact->outfile);
  }
  return s;
}

Status DBImpl::FinishCompactionOutputFile(CompactionState* compact,
                                          Iterator* input) {
  assert(compact != nullptr);
  assert(compact->outfile != nullptr);
  assert(compact->builder != nullptr);

  const uint64_t output_number = compact->current_output()->number;
  assert(output_number != 0);

  // Check for iterator errors
  Status s = input->status();
  const uint64_t current_entries = compact->builder->NumEntries();
  if (s.ok()) {
    s = compact->builder->Finish();
  } else {
    compact->builder->Abandon();
  }
  const uint64_t current_bytes = compact->builder->FileSize();
  compact->current_output()->file_size = current_bytes;
  compact->total_bytes += current_bytes;
  delete compact->builder;
  compact->builder = nullptr;

  // Finish and check for file errors
  if (s.ok()) {
    s = compact->outfile->Sync();
  }
  if (s.ok()) {
    s = compact->outfile->Close();
  }
  delete compact->outfile;
  compact->outfile = nullptr;

  if (s.ok() && current_entries > 0) {
    // Verify that the table is usable
    Iterator* iter =
        table_cache_->NewIterator(ReadOptions(), output_number, current_bytes);
    s = iter->status();
    delete iter;
    if (s.ok()) {
      Log(options_.info_log, "Generated table #%llu@%d: %lld keys, %lld bytes",
          (unsigned long long)output_number, compact->compaction->level(),
          (unsigned long long)current_entries,
          (unsigned long long)current_bytes);
    }
  }
  return s;
}

Status DBImpl::InstallCompactionResults(CompactionState* compact) {
  mutex_.AssertHeld();
  Log(options_.info_log, "Compacted %d@%d + %d@%d files => %lld bytes",
      compact->compaction->num_input_files(0), compact->compaction->level(),
      compact->compaction->num_input_files(1), compact->compaction->level() + 1,
      static_cast<long long>(compact->total_bytes));
  Log(options_.info_log,
      "CPU compaction finished: input bytes: %llu, actual: %llu us",
      static_cast<unsigned long long>(
          CompactionInputBytes(compact->compaction)),
      static_cast<unsigned long long>(env_->NowMicros() -
                                      compact->start_micros));

  // Add compaction outputs
  compact->compaction->AddInputDeletions(compact->compaction->edit());
  const int level = compact->compaction->level();
  for (size_t i = 0; i < compact->outputs.size(); i++) {
    const CompactionState::Output& out = compact->outputs[i];
    compact->compaction->edit()->AddFile(level + 1, out.number, out.file_size,
                                         out.smallest, out.largest);
  }
  return versions_->LogAndApply(compact->compaction->edit(), &mutex_);
}

Status DBImpl::DoCompactionWork(CompactionState* compact) {
  const uint64_t start_micros = env_->NowMicros();
  int64_t imm_micros = 0;  // Micros spent doing imm_ compactions
  // Temporary profiling hooks for the GPU compaction work (set
  // LEVELDB_PROFILE_COMPACTION=1 to print a per-compaction breakdown).
  const bool profile = std::getenv("LEVELDB_PROFILE_COMPACTION") != nullptr;
  uint64_t prof_add = 0, prof_finish = 0, prof_open = 0;

  Log(options_.info_log, "Compacting %d@%d + %d@%d files",
      compact->compaction->num_input_files(0), compact->compaction->level(),
      compact->compaction->num_input_files(1),
      compact->compaction->level() + 1);

  assert(versions_->NumLevelFiles(compact->compaction->level()) > 0);
  assert(compact->builder == nullptr);
  assert(compact->outfile == nullptr);
  if (snapshots_.empty()) {
    compact->smallest_snapshot = versions_->LastSequence();
  } else {
    compact->smallest_snapshot = snapshots_.oldest()->sequence_number();
  }

  // Release mutex while we're actually doing the compaction work
  mutex_.Unlock();

  Status status;
  bool gpu_done = false;
#ifdef LEVELDB_GPU_COMPACTION
  if (compact->use_gpu && options_.compaction_backend == kCompactionGPU) {
    status = RunGpuCompaction(compact);
    if (status.IsNotSupportedError()) {
      Log(options_.info_log, "GPU compaction skipped: %s",
          status.ToString().c_str());
      status = Status::OK();
    } else {
      gpu_done = true;
    }
  }
#endif

  if (!gpu_done) {
  // versions_ is guarded by mutex_; build the input iterator under the
  // lock (as upstream does), then release it for the merge loop.
  mutex_.Lock();
  Iterator* input = versions_->MakeInputIterator(compact->compaction);
  mutex_.Unlock();
  input->SeekToFirst();
  ParsedInternalKey ikey;
  std::string current_user_key;
  bool has_current_user_key = false;
  SequenceNumber last_sequence_for_key = kMaxSequenceNumber;
  while (input->Valid() && !shutting_down_.load(std::memory_order_acquire)) {
    // Prioritize immutable compaction work
    if (has_imm_.load(std::memory_order_relaxed)) {
      const uint64_t imm_start = env_->NowMicros();
      mutex_.Lock();
      if (imm_ != nullptr) {
        CompactMemTable();
        // Wake up MakeRoomForWrite() if necessary.
        background_work_finished_signal_.SignalAll();
      }
      mutex_.Unlock();
      imm_micros += (env_->NowMicros() - imm_start);
    }

    Slice key = input->key();
    if (compact->compaction->ShouldStopBefore(key) &&
        compact->builder != nullptr) {
      const uint64_t prof_t0 = profile ? env_->NowMicros() : 0;
      status = FinishCompactionOutputFile(compact, input);
      if (profile) prof_finish += env_->NowMicros() - prof_t0;
      if (!status.ok()) {
        break;
      }
    }

    // Handle key/value, add to state, etc.
    bool drop = false;
    if (!ParseInternalKey(key, &ikey)) {
      // Do not hide error keys
      current_user_key.clear();
      has_current_user_key = false;
      last_sequence_for_key = kMaxSequenceNumber;
    } else {
      if (!has_current_user_key ||
          user_comparator()->Compare(ikey.user_key, Slice(current_user_key)) !=
              0) {
        // First occurrence of this user key
        current_user_key.assign(ikey.user_key.data(), ikey.user_key.size());
        has_current_user_key = true;
        last_sequence_for_key = kMaxSequenceNumber;
      }

      if (last_sequence_for_key <= compact->smallest_snapshot) {
        // Hidden by an newer entry for same user key
        drop = true;  // (A)
      } else if (ikey.type == kTypeDeletion &&
                 ikey.sequence <= compact->smallest_snapshot &&
                 compact->compaction->IsBaseLevelForKey(ikey.user_key)) {
        // For this user key:
        // (1) there is no data in higher levels
        // (2) data in lower levels will have larger sequence numbers
        // (3) data in layers that are being compacted here and have
        //     smaller sequence numbers will be dropped in the next
        //     few iterations of this loop (by rule (A) above).
        // Therefore this deletion marker is obsolete and can be dropped.
        drop = true;
      }

      last_sequence_for_key = ikey.sequence;
    }
#if 0
    Log(options_.info_log,
        "  Compact: %s, seq %d, type: %d %d, drop: %d, is_base: %d, "
        "%d smallest_snapshot: %d",
        ikey.user_key.ToString().c_str(),
        (int)ikey.sequence, ikey.type, kTypeValue, drop,
        compact->compaction->IsBaseLevelForKey(ikey.user_key),
        (int)last_sequence_for_key, (int)compact->smallest_snapshot);
#endif

    if (!drop) {
      // Open output file if necessary
      if (compact->builder == nullptr) {
        const uint64_t prof_t0 = profile ? env_->NowMicros() : 0;
        status = OpenCompactionOutputFile(compact);
        if (profile) prof_open += env_->NowMicros() - prof_t0;
        if (!status.ok()) {
          break;
        }
      }
      if (compact->builder->NumEntries() == 0) {
        compact->current_output()->smallest.DecodeFrom(key);
      }
      compact->current_output()->largest.DecodeFrom(key);
      const uint64_t prof_t0 = profile ? env_->NowMicros() : 0;
      compact->builder->Add(key, input->value());
      if (profile) prof_add += env_->NowMicros() - prof_t0;

      // Close output file if it is big enough
      if (compact->builder->FileSize() >=
          compact->compaction->MaxOutputFileSize()) {
        const uint64_t prof_t0 = profile ? env_->NowMicros() : 0;
        status = FinishCompactionOutputFile(compact, input);
        if (profile) prof_finish += env_->NowMicros() - prof_t0;
        if (!status.ok()) {
          break;
        }
      }
    }

    input->Next();
  }

  if (status.ok() && shutting_down_.load(std::memory_order_acquire)) {
    status = Status::IOError("Deleting DB during compaction");
  }
  if (status.ok() && compact->builder != nullptr) {
    const uint64_t prof_t0 = profile ? env_->NowMicros() : 0;
    status = FinishCompactionOutputFile(compact, input);
    if (profile) prof_finish += env_->NowMicros() - prof_t0;
  }
  if (status.ok()) {
    status = input->status();
  }
  delete input;
  input = nullptr;
  }  // !gpu_done

  CompactionStats stats;
  stats.micros = env_->NowMicros() - start_micros - imm_micros;
  for (int which = 0; which < 2; which++) {
    for (int i = 0; i < compact->compaction->num_input_files(which); i++) {
      stats.bytes_read += compact->compaction->input(which, i)->file_size;
    }
  }
  for (size_t i = 0; i < compact->outputs.size(); i++) {
    stats.bytes_written += compact->outputs[i].file_size;
  }

  if (profile) {
    const uint64_t total = env_->NowMicros() - start_micros - imm_micros;
    const uint64_t acc = prof_add + prof_finish + prof_open;
    const uint64_t rest = total > acc ? total - acc : 0;
    fprintf(stderr,
            "[compaction-profile] total %llu us | encode %llu us | finish %llu "
            "us | open %llu us | read+merge %llu us | in %llu B out %llu B | "
            "%s\n",
            (unsigned long long)total, (unsigned long long)prof_add,
            (unsigned long long)prof_finish, (unsigned long long)prof_open,
            (unsigned long long)rest, (unsigned long long)stats.bytes_read,
            (unsigned long long)stats.bytes_written, status.ToString().c_str());
  }

  mutex_.Lock();
  stats_[compact->compaction->level() + 1].Add(stats);

  if (status.ok()) {
    status = InstallCompactionResults(compact);
  }
  if (!status.ok()) {
    RecordBackgroundError(status);
  }
  VersionSet::LevelSummaryStorage tmp;
  Log(options_.info_log, "compacted to: %s", versions_->LevelSummary(&tmp));
  return status;
}

#ifdef LEVELDB_GPU_COMPACTION
namespace {

// Copies the user key bytes of a merged record into out.
void MergedUserKey(const gpu_merge::MergedRecord& rec, char* out) {
  for (unsigned int i = 0; i < rec.klen; ++i) {
    out[i] = static_cast<char>(i < 8 ? (rec.k0 >> (8 * i)) & 0xff
                                     : (rec.k1 >> (8 * (i - 8))) & 0xff);
  }
}

// Builds the internal key of a merged record: user key followed by the
// little-endian sequence/type tag.
// Writes the 24-byte internal key into `out` without allocating.
void MergedInternalKeyTo(const gpu_merge::MergedRecord& rec, char* out) {
  if (rec.klen > 0) MergedUserKey(rec, out);
  const uint64_t tag =
      (static_cast<uint64_t>(rec.seq) << 8) | static_cast<uint64_t>(rec.type);
  for (int i = 0; i < 8; ++i) {
    out[rec.klen + i] = static_cast<char>((tag >> (8 * i)) & 0xff);
  }
}


// Writes the encoded output files on a helper thread so that the device side
// encodes the next file while the previous one reaches the disk. Only the
// compaction thread hands files over, so the queue never has more than
// `depth` entries.
class GpuFileWriter {
 public:
  // A depth of zero writes on the calling thread, which keeps the profiling
  // comparison between the serial and the pipelined form meaningful.
  GpuFileWriter(leveldb::Env* env, size_t depth) : env_(env), depth_(depth) {
    if (depth_ > 0) {
      // Four writers overlap the fsync of up to four output files. The count
      // is overridable for measurement.
      int workers = 4;
      if (const char* e = std::getenv("LEVELDB_GPU_WRITERS")) workers = std::atoi(e);
      if (workers < 1) workers = 1;
      for (int i = 0; i < workers; ++i) {
        threads_.emplace_back(&GpuFileWriter::Loop, this);
      }
    }
  }

  ~GpuFileWriter() { Finish(); }

  // Hands one encoded file to the writer. `data` is a pinned staging slot owned
  // by the encoder and is released once the bytes reach the disk. Blocks while
  // `depth` files are still pending.
  void Submit(const std::string& fname, const unsigned char* data, size_t bytes,
              int slot) {
    if (depth_ == 0) {
      const leveldb::Status s = Write(fname, data, bytes);
      if (!s.ok()) {
        std::unique_lock<std::mutex> lock(mu_);
        if (error_.ok()) error_ = s;
      }
      if (slot >= 0) gpuenc::ReleaseStaged(slot);
      return;
    }
    std::unique_lock<std::mutex> lock(mu_);
    while (queue_.size() >= depth_ && !done_) {
      cv_.wait(lock);
    }
    Task task;
    task.fname = fname;
    task.data = data;
    task.bytes = bytes;
    task.slot = slot;
    queue_.push_back(std::move(task));
    cv_.notify_all();
  }

  // Time the writer spent inside file creation, append and fsync.
  uint64_t WriteMicros() {
    std::unique_lock<std::mutex> lock(mu_);
    return write_us_;
  }

  // Waits for every pending file and returns the first error.
  leveldb::Status Finish() {
    {
      std::unique_lock<std::mutex> lock(mu_);
      done_ = true;
      cv_.notify_all();
    }
    for (auto& t : threads_) {
      if (t.joinable()) t.join();
    }
    std::unique_lock<std::mutex> lock(mu_);
    return error_;
  }

 private:
  struct Task {
    std::string fname;
    const unsigned char* data = nullptr;
    size_t bytes = 0;
    int slot = -1;
  };

  void Loop() {
    for (;;) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return !queue_.empty() || done_; });
        if (queue_.empty()) return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      const uint64_t w0 = env_->NowMicros();
      const leveldb::Status s = Write(task.fname, task.data, task.bytes);
      const uint64_t w1 = env_->NowMicros();
      if (task.slot >= 0) gpuenc::ReleaseStaged(task.slot);
      std::unique_lock<std::mutex> lock(mu_);
      write_us_ += w1 - w0;
      if (!s.ok() && error_.ok()) error_ = s;
      cv_.notify_all();
    }
  }

  // Creates the file, appends the encoded bytes and forces them to the disk.
  leveldb::Status Write(const std::string& fname, const unsigned char* data,
                        size_t bytes) {
    leveldb::WritableFile* file = nullptr;
    leveldb::Status s = env_->NewWritableFile(fname, &file);
    if (s.ok()) {
      const uint64_t a0 = env_->NowMicros();
      s = file->Append(leveldb::Slice(reinterpret_cast<const char*>(data), bytes));
      const uint64_t a1 = env_->NowMicros();
      if (s.ok()) s = file->Sync();
      const uint64_t a2 = env_->NowMicros();
      const leveldb::Status close_status = file->Close();
      if (s.ok()) s = close_status;
      delete file;
      append_us_ += a1 - a0;
      sync_us_ += a2 - a1;
    }
    return s;
  }

 public:
  // Time split inside the writer: append to the page cache versus flush to disk.
  uint64_t AppendMicros() {
    std::unique_lock<std::mutex> lock(mu_);
    return append_us_;
  }
  uint64_t SyncMicros() {
    std::unique_lock<std::mutex> lock(mu_);
    return sync_us_;
  }

 private:

  leveldb::Env* const env_;
  const size_t depth_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Task> queue_;
  bool done_ = false;
  std::vector<std::thread> threads_;
  leveldb::Status error_;
  uint64_t write_us_ = 0;
  uint64_t append_us_ = 0;
  uint64_t sync_us_ = 0;
};

// Adapter between gpu_merge's trampoline and Compaction::IsBaseLevelForKey().
bool IsBaseLevelThunk(void* ctx, const char* user_key, size_t len) {
  return static_cast<Compaction*>(ctx)->IsBaseLevelForKey(Slice(user_key, len));
}

void MergedInternalKey(const gpu_merge::MergedRecord& rec, std::string* out) {
  out->assign(rec.klen + 8, '\0');
  if (rec.klen > 0) MergedUserKey(rec, &(*out)[0]);
  const uint64_t tag =
      (static_cast<uint64_t>(rec.seq) << 8) | static_cast<uint64_t>(rec.type);
  for (int i = 0; i < 8; ++i) {
    (*out)[rec.klen + i] = static_cast<char>((tag >> (8 * i)) & 0xff);
  }
}

// Number of range partition boundaries used by the device merge.
int GpuMergePivots() {
  static const int pivots = []() {
    const char* s = std::getenv("LEVELDB_GPU_PIVOTS");
    const int v = s == nullptr ? 1024 : std::atoi(s);
    return v > 0 ? v : 1024;
  }();
  return pivots;
}

}  // namespace

Status DBImpl::RunCpuRangeCompaction(Compaction* c, const std::string& begin,
                                     const std::string& end,
                                     CompactionState* out) {
  Iterator* input = versions_->MakeInputIterator(c);
  if (begin.empty()) {
    input->SeekToFirst();
  } else {
    InternalKey start(begin, kMaxSequenceNumber, kTypeValue);
    input->Seek(start.Encode());
  }

  ParsedInternalKey ikey;
  std::string current_user_key;
  bool has_current_user_key = false;
  SequenceNumber last_sequence_for_key = kMaxSequenceNumber;
  Status status;

  while (input->Valid() &&
         !shutting_down_.load(std::memory_order_acquire)) {
    Slice key = input->key();
    bool drop = false;
    if (!ParseInternalKey(key, &ikey)) {
      current_user_key.clear();
      has_current_user_key = false;
      last_sequence_for_key = kMaxSequenceNumber;
    } else {
      if (!begin.empty() &&
          user_comparator()->Compare(ikey.user_key, Slice(begin)) < 0) {
        input->Next();
        continue;
      }
      if (!end.empty() &&
          user_comparator()->Compare(ikey.user_key, Slice(end)) >= 0) {
        break;
      }
      if (!has_current_user_key ||
          user_comparator()->Compare(ikey.user_key,
                                     Slice(current_user_key)) != 0) {
        current_user_key.assign(ikey.user_key.data(), ikey.user_key.size());
        has_current_user_key = true;
        last_sequence_for_key = kMaxSequenceNumber;
      }
      if (last_sequence_for_key <= out->smallest_snapshot) {
        drop = true;
      } else if (ikey.type == kTypeDeletion &&
                 ikey.sequence <= out->smallest_snapshot &&
                 c->IsBaseLevelForKey(ikey.user_key)) {
        drop = true;
      }
      last_sequence_for_key = ikey.sequence;
    }

    if (!drop) {
      if (out->builder == nullptr) {
        status = OpenCompactionOutputFile(out);
        if (!status.ok()) break;
      }
      if (out->builder->NumEntries() == 0) {
        out->current_output()->smallest.DecodeFrom(key);
      }
      out->current_output()->largest.DecodeFrom(key);
      out->builder->Add(key, input->value());
      if (out->builder->FileSize() >= c->MaxOutputFileSize()) {
        status = FinishCompactionOutputFile(out, input);
        if (!status.ok()) break;
      }
    }
    input->Next();
  }

  if (status.ok() && shutting_down_.load(std::memory_order_acquire)) {
    status = Status::IOError("Deleting DB during compaction");
  }
  if (status.ok() && out->builder != nullptr) {
    status = FinishCompactionOutputFile(out, input);
  }
  if (status.ok()) {
    status = input->status();
  }
  delete input;
  return status;
}

Status DBImpl::RunGpuCompaction(CompactionState* compact) {
  MutexLock gpu_lock(&gpu_compaction_mutex_);
  Compaction* const c = compact->compaction;
  const bool profile = std::getenv("LEVELDB_PROFILE_COMPACTION") != nullptr;
  const uint64_t t_start = env_->NowMicros();
  uint64_t t_merge = 0, t_dedup = 0, t_encode = 0, t_write = 0;
  uint64_t t_split = 0, t_build = 0, t_flush = 0, t_finish = 0;
  double e_plan = 0, e_index = 0, e_alloc = 0, e_enc = 0, e_d2h = 0;

  // Filtered tables were once kept off the device path because copies out of
  // pinned staging buffers occasionally faulted inside the driver. Staging now
  // uses pageable memory by default, and the fault no longer reproduces in
  // stress runs, so filtered tables take the device path as well.
  // LEVELDB_GPU_NO_FILTER=1 restores the CPU-only behaviour.
  if (options_.filter_policy != nullptr &&
      std::getenv("LEVELDB_GPU_NO_FILTER") != nullptr) {
    return Status::NotSupported("filtered tables stay on the CPU path");
  }

  // The device encoder always writes uncompressed data blocks. When a real
  // compression library is linked in, a non-default compression option would
  // silently change the output format, so fall back to the CPU path instead.
#if HAVE_SNAPPY || HAVE_ZSTD
  if (options_.compression != kNoCompression) {
    return Status::NotSupported(
        "compression is enabled; the GPU encoder writes uncompressed blocks");
  }
#endif

  std::vector<std::string> paths;
  uint64_t input_bytes = 0;
  for (int which = 0; which < 2; ++which) {
    for (int i = 0; i < c->num_input_files(which); ++i) {
      const FileMetaData* f = c->input(which, i);
      paths.push_back(TableFileName(dbname_, f->number));
      input_bytes += f->file_size;
    }
  }
  if (paths.empty()) {
    return Status::NotSupported("no input files");
  }
  // The fixed byte threshold applies to callers that bypass the picker
  // (manual compactions) under the default legacy scheduler; with
  // LEVELDB_GPU_MODEL_SCHED=1 the byte threshold is decided in
  // ChooseGpuBackend, not here.
  if ((std::getenv("LEVELDB_GPU_MODEL_SCHED") == nullptr ||
       std::getenv("LEVELDB_GPU_MODEL_SCHED")[0] != '1') &&
      input_bytes < options_.gpu_compaction_min_bytes) {
    return Status::NotSupported("inputs are below the GPU threshold");
  }
  if (paths.size() > 32) {
    return Status::NotSupported("too many input files");
  }
  // Sample the first record of the first input file: with large values the
  // compaction is bound by I/O and the extra copies of the device path lose.
  {
    // Opened outside the table cache: a cached iterator would evict entries the
    // CPU fallback is about to use.
    const FileMetaData* f = c->input(0, 0);
    Table* table = nullptr;
    RandomAccessFile* file = nullptr;
    size_t value_size = 0;
    if (env_->NewRandomAccessFile(TableFileName(dbname_, f->number), &file).ok() &&
        Table::Open(options_, file, f->file_size, &table).ok()) {
      Iterator* sample = table->NewIterator(ReadOptions());
      sample->SeekToFirst();
      if (sample->Valid()) value_size = sample->value().size();
      delete sample;
      delete table;
    }
    delete file;
    if (value_size > options_.gpu_compaction_max_value_size &&
        std::getenv("LEVELDB_GPU_IGNORE_VALUE_LIMIT") == nullptr) {
      return Status::NotSupported("values are above the GPU threshold");
    }
  }

  gpu_merge::TrimOptions trim;
  trim.enabled = options_.gpu_device_trim;
  trim.smallest_snapshot = compact->smallest_snapshot;
  trim.is_base_level = &IsBaseLevelThunk;
  trim.ctx = c;

  const size_t outputs_before = compact->outputs.size();
  const uint64_t bytes_before = compact->total_bytes;

  // Splits the inputs into user key ranges when they exceed the device budget.
  std::vector<std::string> bounds;
  bool ranged = false;
  const size_t budget = gpu_merge::MemoryBudget();
  if (budget != 0 && static_cast<size_t>(input_bytes) > budget) {
    std::string perr;
    if (!gpu_merge::PlanRanges(paths, &bounds, &perr)) {
      return Status::NotSupported("gpu range planning failed: " + perr);
    }
    if (bounds.empty()) {
      return Status::NotSupported("inputs exceed the device budget");
    }
    ranged = true;
  }

  // The CPU can merge a disjoint key range while the device merges the rest.
  // The percentage selects how much of the key space the CPU takes.
  size_t cpu_percent = 0;
  if (const char* e = std::getenv("LEVELDB_GPU_CPU_PERCENT")) {
    const int v = std::atoi(e);
    if (v > 0 && v < 100) cpu_percent = static_cast<size_t>(v);
  }
  // Range planning walks every input record, so it is only worthwhile for
  // jobs large enough to offset that scan.
  if (cpu_percent != 0 && !ranged && input_bytes >= (256ull << 20)) {
    std::string perr;
    if (gpu_merge::PlanRanges(paths, &bounds, &perr, 64ull << 20) &&
        !bounds.empty()) {
      ranged = true;
    }
  }

  // Creates the asynchronous writer used for the output files.
  // Eight queued files keep four writers busy; the encoder provides eight
  // staging slots.
  size_t write_depth = options_.gpu_async_write ? 8 : 0;
  if (const char* e = std::getenv("LEVELDB_GPU_WRITE_DEPTH")) {
    const int d = std::atoi(e);
    if (d >= 0) write_depth = static_cast<size_t>(d);
  }
  GpuFileWriter writer(env_, write_depth);

  // Removes the outputs submitted by this call and clears their pending state.
  auto abort_gpu = [&]() {
    writer.Finish();
    std::vector<uint64_t> numbers;
    for (size_t i = outputs_before; i < compact->outputs.size(); ++i) {
      numbers.push_back(compact->outputs[i].number);
    }
    compact->outputs.resize(outputs_before);
    compact->total_bytes = bytes_before;
    {
      MutexLock l(&mutex_);
      for (uint64_t n : numbers) pending_outputs_.erase(n);
    }
    for (uint64_t n : numbers) {
      env_->DeleteFile(TableFileName(dbname_, n));
    }
  };

  uint64_t total_records = 0;
  uint64_t total_kept = 0;
  gpu_merge::Stats last_stats;
  // Becomes true once the first output file is submitted. An encode failure
  // before any output falls back to the CPU path; after outputs exist the
  // failure is reported as an I/O error instead of silently redoing the work.
  bool wrote_output = false;

  // Merges [begin, end), drops hidden versions, splits the result into output
  // files and submits each file to the writer. An unbounded range uses the
  // whole-table merge.
  auto process_range = [&](const std::string& begin, const std::string& end,
                           bool bounded, bool* over_budget) -> Status {
    if (over_budget != nullptr) *over_budget = false;
    // Holds the merge output for the current range.
    static thread_local std::vector<gpu_merge::MergedRecord> records;
    records.clear();
    gpu_merge::DeviceValues values;
    // Releases the device value view when the range ends.
    struct ValuesRelease {
      gpu_merge::DeviceValues* values;
      ~ValuesRelease() { gpu_merge::ReleaseValues(values); }
    } values_release{&values};
    gpu_merge::Stats mstats;
    std::string err;
    const bool record_encode =
        !bounded && trim.enabled && options_.filter_policy == nullptr &&
        std::getenv("LEVELDB_GPU_NO_RECORD_ENCODE") == nullptr;
    gpu_merge::DeviceRecords device_records;
    const uint64_t tm0 = profile ? env_->NowMicros() : 0;
    const bool merged =
        record_encode
            ? gpu_merge::MergeDevice(paths, GpuMergePivots(), &device_records, &values,
                                     &mstats, &err, &trim)
            : (bounded ? gpu_merge::MergeRange(paths, begin, end, GpuMergePivots(),
                                               &records, &values, &mstats, &err,
                                               trim.enabled ? &trim : nullptr)
                       : gpu_merge::Merge(paths, GpuMergePivots(), &records, &values,
                                          &mstats, &err, trim.enabled ? &trim : nullptr));
    if (!merged) {
      if (over_budget != nullptr) *over_budget = gpu_merge::OverBudget();
      return Status::NotSupported("gpu merge failed: " + err);
    }
    if (profile) t_merge += env_->NowMicros() - tm0;
    last_stats = mstats;
    total_records += mstats.records;
    if (record_encode) {
      total_kept += mstats.kept;
      if (device_records.count != mstats.kept) {
        return Status::NotSupported("device record count mismatch");
      }
      if (device_records.count == 0) {
        Log(options_.info_log, "GPU compaction dropped every record");
        return Status::OK();
      }
      gpuenc::RecordPlan plan;
      struct PlanRelease {
        gpuenc::RecordPlan* plan;
        ~PlanRelease() { gpuenc::ReleaseRecordPlan(plan); }
      } plan_release{&plan};
      std::string perr;
      const uint64_t tp0 = profile ? env_->NowMicros() : 0;
      if (!gpuenc::BuildRecordPlan(device_records.data, device_records.count,
                                   options_.block_size,
                                   options_.block_restart_interval, &plan, &perr)) {
        return Status::NotSupported("gpu record plan failed: " + perr);
      }
      if (profile) t_build += env_->NowMicros() - tp0;

      size_t max_file_size = static_cast<size_t>(c->MaxOutputFileSize());
      if (options_.gpu_compaction_max_file_size > max_file_size) {
        max_file_size = options_.gpu_compaction_max_file_size;
      }
      if (input_bytes >= (1ull << 30) && max_file_size < (64ull << 20)) {
        max_file_size = 64ull << 20;
      }

      auto flush_blocks = [&](size_t b0, size_t b1) -> Status {
        unsigned char* staged = nullptr;
        size_t staged_bytes = 0;
        int staged_slot = -1;
        gpuenc::EncodeStats estats;
        std::string eerr;
        const uint64_t t_enc0 = profile ? env_->NowMicros() : 0;
        if (!gpuenc::GpuEncodeTableFromPlan(
                plan, static_cast<unsigned int>(b0), static_cast<unsigned int>(b1),
                device_records.data, values.data, options_.block_restart_interval,
                &staged, &staged_bytes, &staged_slot, &estats, &eerr)) {
          return wrote_output
                     ? Status::IOError("gpu record encode failed: " + eerr)
                     : Status::NotSupported("gpu record encode failed: " + eerr);
        }
        if (profile) t_encode += env_->NowMicros() - t_enc0;
        e_plan += estats.plan_ms;
        e_index += estats.index_ms;
        e_alloc += estats.alloc_ms;
        e_enc += estats.encode_ms + estats.crc_ms;
        e_d2h += estats.d2h_ms;
        uint64_t number;
        {
          MutexLock l(&mutex_);
          number = versions_->NewFileNumber();
          pending_outputs_.insert(number);
        }
        const std::string fname = TableFileName(dbname_, number);
        writer.Submit(fname, staged, staged_bytes, staged_slot);
        CompactionState::Output out;
        out.number = number;
        out.file_size = staged_bytes;
        out.smallest.DecodeFrom(Slice(plan.blocks[b0].first_key));
        out.largest.DecodeFrom(Slice(plan.blocks[b1 - 1].last_key));
        compact->outputs.push_back(out);
        compact->total_bytes += out.file_size;
        wrote_output = true;
        uint64_t keys = 0;
        for (size_t b = b0; b < b1; ++b) keys += plan.blocks[b].count;
        Log(options_.info_log,
            "Generated table #%llu@%d: %llu keys, %llu bytes (gpu) record-encoded",
            static_cast<unsigned long long>(number), c->level() + 1,
            static_cast<unsigned long long>(keys),
            static_cast<unsigned long long>(out.file_size));
        return Status::OK();
      };

      size_t block_begin = 0;
      uint64_t chunk_bytes = 0;
      for (size_t b = 0; b < plan.blocks.size(); ++b) {
        if (shutting_down_.load(std::memory_order_acquire)) {
          return Status::IOError("Deleting DB during compaction");
        }
        const uint64_t block_bytes = plan.blocks[b].size + 5;
        const bool stop =
            c->ShouldStopBefore(Slice(plan.blocks[b].first_key));
        if (chunk_bytes > 0 &&
            (stop || chunk_bytes + block_bytes > max_file_size)) {
          const Status st = flush_blocks(block_begin, b);
          if (!st.ok()) return st;
          block_begin = b;
          chunk_bytes = 0;
        }
        chunk_bytes += block_bytes;
      }
      return flush_blocks(block_begin, plan.blocks.size());
    }
    for (const gpu_merge::MergedRecord& rec : records) {
      if (rec.klen != 16) {
        return Status::NotSupported("user keys must be 16 bytes long");
      }
    }

    // Drops versions hidden by a newer record or by the oldest snapshot.
    const uint64_t td0 = profile ? env_->NowMicros() : 0;
    std::vector<gpu_merge::MergedRecord> kept;
    if (trim.enabled) {
      kept.swap(records);
      records.clear();
    } else {
      kept.reserve(records.size());
      std::string current_user_key;
      bool has_current_user_key = false;
      SequenceNumber last_sequence_for_key = kMaxSequenceNumber;
      char keybuf[16];
      for (const gpu_merge::MergedRecord& rec : records) {
        if (shutting_down_.load(std::memory_order_acquire)) {
          return Status::IOError("Deleting DB during compaction");
        }
        MergedUserKey(rec, keybuf);
        const Slice ukey(keybuf, rec.klen);
        if (!has_current_user_key ||
            user_comparator()->Compare(ukey, Slice(current_user_key)) != 0) {
          current_user_key.assign(ukey.data(), ukey.size());
          has_current_user_key = true;
          last_sequence_for_key = kMaxSequenceNumber;
        }
        bool drop = false;
        if (last_sequence_for_key <= compact->smallest_snapshot) {
          drop = true;
        } else if (rec.type == kTypeDeletion &&
                   rec.seq <= compact->smallest_snapshot &&
                   c->IsBaseLevelForKey(ukey)) {
          drop = true;
        }
        last_sequence_for_key = rec.seq;
        if (!drop) kept.push_back(rec);
      }
    }
    if (profile) t_dedup += env_->NowMicros() - td0;
    total_kept += kept.size();
    if (kept.empty()) {
      Log(options_.info_log, "GPU compaction dropped every record");
      return Status::OK();
    }

    size_t max_file_size = static_cast<size_t>(c->MaxOutputFileSize());
    if (options_.gpu_compaction_max_file_size > max_file_size) {
      max_file_size = options_.gpu_compaction_max_file_size;
    }
    if (input_bytes >= (1ull << 30) && max_file_size < (64ull << 20)) {
      max_file_size = 64ull << 20;
    }

    // Builds the internal keys and value offsets for the range.
    const uint64_t t_keys0 = profile ? env_->NowMicros() : 0;
    const size_t nkept = kept.size();
    std::vector<unsigned char> ikeys(nkept * 24);
    std::vector<unsigned int> val_off(nkept);
    std::vector<unsigned int> val_len(nkept);
    for (size_t i = 0; i < nkept; ++i) {
      if (shutting_down_.load(std::memory_order_acquire)) {
        return Status::IOError("Deleting DB during compaction");
      }
      // MergedRecord stores the user key as two little-endian words and the tag
      // as (seq << 8) | type, so the 24 byte internal key is three stores.
      const gpu_merge::MergedRecord& rec = kept[i];
      uint64_t* dst = reinterpret_cast<uint64_t*>(&ikeys[i * 24]);
      dst[0] = rec.k0;
      dst[1] = rec.k1;
      dst[2] = (static_cast<uint64_t>(rec.seq) << 8) | static_cast<uint64_t>(rec.type);
      val_off[i] = rec.val_off;
      val_len[i] = rec.val_len;
    }
    if (profile) t_build += env_->NowMicros() - t_keys0;

    // Encodes [begin, end) into one output file and appends its metadata.
    auto flush_chunk = [&](size_t begin, size_t end) -> Status {
      // The value bytes stay in device memory across the merge, so each output
      // file only uploads its internal keys and two offset arrays.
      const uint64_t t_bld0 = profile ? env_->NowMicros() : 0;
      const unsigned char* chunk_keys = ikeys.data() + begin * 24;
      if (profile) t_build += env_->NowMicros() - t_bld0;
      // The encoder writes into a pinned staging slot that the writer consumes
      // directly, so an encoded file is copied once from the device.
      unsigned char* staged = nullptr;
      size_t staged_bytes = 0;
      int staged_slot = -1;
      gpuenc::EncodeStats estats;
      std::string eerr;
      const uint64_t t_enc0 = profile ? env_->NowMicros() : 0;
      if (!gpuenc::GpuEncodeTableStaged(
              chunk_keys, static_cast<unsigned int>(end - begin), val_off.data() + begin,
              val_len.data() + begin, values.data, options_.block_size,
              options_.block_restart_interval, &staged, &staged_bytes, &staged_slot, &estats,
              &eerr, options_.filter_policy)) {
        return wrote_output ? Status::IOError("gpu encode failed: " + eerr)
                            : Status::NotSupported("gpu encode failed: " + eerr);
      }
      if (profile) t_encode += env_->NowMicros() - t_enc0;
      e_plan += estats.plan_ms;
      e_index += estats.index_ms;
      e_alloc += estats.alloc_ms;
      e_enc += estats.encode_ms + estats.crc_ms;
      e_d2h += estats.d2h_ms;
      uint64_t number;
      {
        MutexLock l(&mutex_);
        number = versions_->NewFileNumber();
        pending_outputs_.insert(number);
      }
      const std::string fname = TableFileName(dbname_, number);
      const size_t file_size = staged_bytes;
      const uint64_t t_wr0 = profile ? env_->NowMicros() : 0;
      writer.Submit(fname, staged, staged_bytes, staged_slot);
      if (profile) t_write += env_->NowMicros() - t_wr0;

      CompactionState::Output out;
      out.number = number;
      out.file_size = file_size;
      out.smallest.DecodeFrom(Slice(reinterpret_cast<const char*>(chunk_keys), 24));
      out.largest.DecodeFrom(Slice(
          reinterpret_cast<const char*>(chunk_keys) + (end - begin - 1) * 24, 24));
      compact->outputs.push_back(out);
      compact->total_bytes += out.file_size;
      wrote_output = true;
      Log(options_.info_log,
          "Generated table #%llu@%d: %lld keys, %lld bytes (gpu)",
          static_cast<unsigned long long>(number), c->level() + 1,
          static_cast<long long>(end - begin),
          static_cast<long long>(out.file_size));
      return Status::OK();
    };

    // Calls ShouldStopBefore() at grandparent boundaries and at the first record.
    const std::vector<FileMetaData*>& gps = c->grandparents();
    const InternalKeyComparator ikey_cmp(user_comparator());
    const uint64_t t_split0 = profile ? env_->NowMicros() : 0;
    size_t chunk_begin = 0;
    uint64_t chunk_bytes = 0;
    size_t gp = 0;
    for (size_t i = 0; i < nkept; ++i) {
      if (shutting_down_.load(std::memory_order_acquire)) {
        return Status::IOError("Deleting DB during compaction");
      }
      const Slice ikey(reinterpret_cast<const char*>(&ikeys[i * 24]), 24);
      bool stop = false;
      if (i == 0) {
        stop = c->ShouldStopBefore(ikey);
      } else if (gp < gps.size() &&
                 ikey_cmp.Compare(ikey, gps[gp]->largest.Encode()) > 0) {
        while (gp < gps.size() && ikey_cmp.Compare(ikey, gps[gp]->largest.Encode()) > 0) {
          ++gp;
        }
        stop = c->ShouldStopBefore(ikey);
      }
      const uint64_t estimate = static_cast<uint64_t>(kept[i].val_len) + 32;
      if (chunk_bytes > 0 && (stop || chunk_bytes + estimate > max_file_size)) {
        const uint64_t tf0 = profile ? env_->NowMicros() : 0;
        const Status s = flush_chunk(chunk_begin, i);
        if (profile) t_flush += env_->NowMicros() - tf0;
        if (!s.ok()) return s;
        chunk_begin = i;
        chunk_bytes = 0;
      }
      chunk_bytes += estimate;
    }
    if (profile) t_split += env_->NowMicros() - t_split0;
    const uint64_t tf0 = profile ? env_->NowMicros() : 0;
    const Status final_status = flush_chunk(chunk_begin, kept.size());
    if (profile) t_flush += env_->NowMicros() - tf0;
    return final_status;
  };

  Status range_status = Status::OK();
  if (!ranged) {
    bool over = false;
    range_status = process_range(std::string(), std::string(), false, &over);
    if (!range_status.ok() && over && budget != 0) {
      // Replans key ranges when the exact record count exceeds the budget.
      std::string perr;
      if (!gpu_merge::PlanRanges(paths, &bounds, &perr) || bounds.empty()) {
        abort_gpu();
        return Status::NotSupported("inputs exceed the device budget");
      }
      ranged = true;
    }
  }
  if (ranged) {
    size_t cpu_ranges = 0;
    const bool parallel = cpu_percent != 0 && bounds.size() >= 2;
    if (parallel) {
      cpu_ranges = bounds.size() * cpu_percent / 100;
      if (cpu_ranges == 0) cpu_ranges = 1;
      if (cpu_ranges >= bounds.size()) cpu_ranges = bounds.size() - 1;
    }

    Compaction* cpu_compaction = nullptr;
    CompactionState* cpu_state = nullptr;
    std::thread cpu_thread;
    Status cpu_status;
    if (parallel) {
      uint64_t cpu_max_file_size = c->MaxOutputFileSize();
      if (options_.gpu_compaction_max_file_size > cpu_max_file_size) {
        cpu_max_file_size = options_.gpu_compaction_max_file_size;
      }
      if (input_bytes >= (1ull << 30) && cpu_max_file_size < (64ull << 20)) {
        cpu_max_file_size = 64ull << 20;
      }
      cpu_compaction = c->CloneForRange(cpu_max_file_size);
      cpu_state = new CompactionState(cpu_compaction, false);
      cpu_state->smallest_snapshot = compact->smallest_snapshot;
      cpu_thread = std::thread([&]() {
        std::string range_begin;
        for (size_t i = 0; i < cpu_ranges && cpu_status.ok(); ++i) {
          const std::string range_end = bounds[i];
          cpu_status = RunCpuRangeCompaction(cpu_compaction, range_begin,
                                             range_end, cpu_state);
          range_begin = range_end;
        }
      });
    }

    // Removes the files and pending entries produced by the CPU ranges.
    auto cleanup_cpu = [&]() {
      if (cpu_state == nullptr) return;
      if (cpu_state->builder != nullptr) {
        cpu_state->builder->Abandon();
        delete cpu_state->builder;
        cpu_state->builder = nullptr;
      }
      delete cpu_state->outfile;
      cpu_state->outfile = nullptr;
      std::vector<uint64_t> numbers;
      for (const auto& out : cpu_state->outputs) numbers.push_back(out.number);
      {
        MutexLock l(&mutex_);
        for (uint64_t n : numbers) pending_outputs_.erase(n);
      }
      for (uint64_t n : numbers) {
        env_->DeleteFile(TableFileName(dbname_, n));
      }
      delete cpu_state;
      cpu_state = nullptr;
      delete cpu_compaction;
      cpu_compaction = nullptr;
    };

    std::string begin;
    Status gpu_status;
    const size_t first_gpu = parallel ? cpu_ranges : 0;
    for (size_t i = first_gpu; i <= bounds.size(); ++i) {
      if (shutting_down_.load(std::memory_order_acquire)) {
        gpu_status = Status::IOError("Deleting DB during compaction");
        break;
      }
      const std::string end = (i < bounds.size()) ? bounds[i] : std::string();
      bool over = false;
      gpu_status = process_range(begin, end, true, &over);
      if (!gpu_status.ok()) break;
      begin = end;
    }
    if (cpu_thread.joinable()) cpu_thread.join();
    if (!cpu_status.ok()) {
      cleanup_cpu();
      abort_gpu();
      return cpu_status;
    }
    if (!gpu_status.ok()) {
      cleanup_cpu();
      abort_gpu();
      return gpu_status;
    }
    if (parallel) {
      for (const auto& out : cpu_state->outputs) {
        compact->outputs.push_back(out);
        compact->total_bytes += out.file_size;
      }
      delete cpu_state;
      cpu_state = nullptr;
      delete cpu_compaction;
      cpu_compaction = nullptr;
      std::stable_sort(
          compact->outputs.begin() + outputs_before, compact->outputs.end(),
          [&](const CompactionState::Output& a,
              const CompactionState::Output& b) {
            return internal_comparator_.Compare(a.smallest.Encode(),
                                                b.smallest.Encode()) < 0;
          });
    }
  } else if (!range_status.ok()) {
    abort_gpu();
    return range_status;
  }

  const uint64_t tfin0 = profile ? env_->NowMicros() : 0;
  const Status write_status = writer.Finish();
  if (profile) t_finish = env_->NowMicros() - tfin0;
  if (!write_status.ok()) return write_status;

  // Fold the measured run into the cost model so the backend decision tracks
  // machine-state drift. The average record size is an EMA over input bytes
  // per record; gpu_ema absorbs the ratio of actual to predicted GPU time.
  {
    const double avg_before = g_cost.avg_record_bytes.load();
    if (total_records > 0 && input_bytes > 0) {
      const double avg_now =
          static_cast<double>(input_bytes) / static_cast<double>(total_records);
      g_cost.avg_record_bytes.store(0.9 * avg_before + 0.1 * avg_now);
    }
    const uint64_t rec_est = EstimateInputRecords(input_bytes);
    const uint64_t predicted_us = PredictGpuMicros(input_bytes, rec_est);
    const uint64_t actual_us = env_->NowMicros() - t_start;
    if (predicted_us > 0 && actual_us > 0) {
      const double ratio =
          static_cast<double>(actual_us) / static_cast<double>(predicted_us);
      g_cost.gpu_ema.store(0.85 * g_cost.gpu_ema.load() + 0.15 * ratio);
    }
    Log(options_.info_log,
        "GPU compaction finished: input bytes: %llu, records: %llu, actual: "
        "%llu us",
        static_cast<unsigned long long>(input_bytes),
        static_cast<unsigned long long>(total_records),
        static_cast<unsigned long long>(actual_us));
  }

  const uint64_t disk_us = profile ? writer.WriteMicros() : 0;
  const uint64_t append_us = profile ? writer.AppendMicros() : 0;
  const uint64_t sync_us = profile ? writer.SyncMicros() : 0;
  if (profile) {
    fprintf(stderr,
            "[gpu-compaction] merge %llu us | dedup %llu us | split %llu us | build %llu us | "
            "encode %llu us | write %llu us | flush %llu us | finish %llu us | disk %llu us | append %llu us | sync %llu us | total %llu us | in %zu files | out %zu files | "
            "%llu records, %llu kept | trim %.1f load %.1f h2d %.1f count %.1f decode %.1f "
            "pivot %.1f place %.1f rank %.1f asm %.1f rec_d2h %.1f fix %.1f other %.1f | "
            "plan %.1f index %.1f alloc %.1f enc %.1f d2h %.1f\n",
            (unsigned long long)t_merge, (unsigned long long)t_dedup,
            (unsigned long long)t_split, (unsigned long long)t_build,
            (unsigned long long)t_encode, (unsigned long long)t_write,
            (unsigned long long)t_flush, (unsigned long long)t_finish,
            (unsigned long long)disk_us, (unsigned long long)append_us,
            (unsigned long long)sync_us,
            (unsigned long long)(env_->NowMicros() - t_start), paths.size(),
            compact->outputs.size(), (unsigned long long)total_records,
            (unsigned long long)total_kept, last_stats.trim_ms, last_stats.load_ms,
            last_stats.h2d_ms,
            last_stats.count_ms, last_stats.decode_ms, last_stats.pivot_ms, last_stats.place_ms,
            last_stats.rank_ms, last_stats.assemble_ms, last_stats.d2h_records_ms, last_stats.fix_ms,
            last_stats.other_ms, e_plan, e_index, e_alloc, e_enc, e_d2h);
  }
  return Status::OK();
}
#endif  // LEVELDB_GPU_COMPACTION

namespace {

struct IterState {
  port::Mutex* const mu;
  Version* const version GUARDED_BY(mu);
  MemTable* const mem GUARDED_BY(mu);
  MemTable* const imm GUARDED_BY(mu);

  IterState(port::Mutex* mutex, MemTable* mem, MemTable* imm, Version* version)
      : mu(mutex), version(version), mem(mem), imm(imm) {}
};

static void CleanupIteratorState(void* arg1, void* arg2) {
  IterState* state = reinterpret_cast<IterState*>(arg1);
  state->mu->Lock();
  state->mem->Unref();
  if (state->imm != nullptr) state->imm->Unref();
  state->version->Unref();
  state->mu->Unlock();
  delete state;
}

}  // anonymous namespace

Iterator* DBImpl::NewInternalIterator(const ReadOptions& options,
                                      SequenceNumber* latest_snapshot,
                                      uint32_t* seed) {
  mutex_.Lock();
  *latest_snapshot = versions_->LastSequence();

  // Collect together all needed child iterators
  std::vector<Iterator*> list;
  list.push_back(mem_->NewIterator());
  mem_->Ref();
  if (imm_ != nullptr) {
    list.push_back(imm_->NewIterator());
    imm_->Ref();
  }
  versions_->current()->AddIterators(options, &list);
  Iterator* internal_iter =
      NewMergingIterator(&internal_comparator_, &list[0], list.size());
  versions_->current()->Ref();

  IterState* cleanup = new IterState(&mutex_, mem_, imm_, versions_->current());
  internal_iter->RegisterCleanup(CleanupIteratorState, cleanup, nullptr);

  *seed = ++seed_;
  mutex_.Unlock();
  return internal_iter;
}

Iterator* DBImpl::TEST_NewInternalIterator() {
  SequenceNumber ignored;
  uint32_t ignored_seed;
  return NewInternalIterator(ReadOptions(), &ignored, &ignored_seed);
}

int64_t DBImpl::TEST_MaxNextLevelOverlappingBytes() {
  MutexLock l(&mutex_);
  return versions_->MaxNextLevelOverlappingBytes();
}

Status DBImpl::Get(const ReadOptions& options, const Slice& key,
                   std::string* value) {
  Status s;
  MutexLock l(&mutex_);
  SequenceNumber snapshot;
  if (options.snapshot != nullptr) {
    snapshot =
        static_cast<const SnapshotImpl*>(options.snapshot)->sequence_number();
  } else {
    snapshot = versions_->LastSequence();
  }

  MemTable* mem = mem_;
  MemTable* imm = imm_;
  Version* current = versions_->current();
  mem->Ref();
  if (imm != nullptr) imm->Ref();
  current->Ref();

  bool have_stat_update = false;
  Version::GetStats stats;

  // Unlock while reading from files and memtables
  {
    mutex_.Unlock();
    // First look in the memtable, then in the immutable memtable (if any).
    LookupKey lkey(key, snapshot);
    if (mem->Get(lkey, value, &s)) {
      // Done
    } else if (imm != nullptr && imm->Get(lkey, value, &s)) {
      // Done
    } else {
      s = current->Get(options, lkey, value, &stats);
      have_stat_update = true;
    }
    mutex_.Lock();
  }

  if (have_stat_update && current->UpdateStats(stats)) {
    MaybeScheduleCompaction();
  }
  mem->Unref();
  if (imm != nullptr) imm->Unref();
  current->Unref();
  return s;
}

Iterator* DBImpl::NewIterator(const ReadOptions& options) {
  SequenceNumber latest_snapshot;
  uint32_t seed;
  Iterator* iter = NewInternalIterator(options, &latest_snapshot, &seed);
  return NewDBIterator(this, user_comparator(), iter,
                       (options.snapshot != nullptr
                            ? static_cast<const SnapshotImpl*>(options.snapshot)
                                  ->sequence_number()
                            : latest_snapshot),
                       seed);
}

void DBImpl::RecordReadSample(Slice key) {
  MutexLock l(&mutex_);
  if (versions_->current()->RecordReadSample(key)) {
    MaybeScheduleCompaction();
  }
}

const Snapshot* DBImpl::GetSnapshot() {
  MutexLock l(&mutex_);
  return snapshots_.New(versions_->LastSequence());
}

void DBImpl::ReleaseSnapshot(const Snapshot* snapshot) {
  MutexLock l(&mutex_);
  snapshots_.Delete(static_cast<const SnapshotImpl*>(snapshot));
}

// Convenience methods
Status DBImpl::Put(const WriteOptions& o, const Slice& key, const Slice& val) {
  return DB::Put(o, key, val);
}

Status DBImpl::Delete(const WriteOptions& options, const Slice& key) {
  return DB::Delete(options, key);
}

Status DBImpl::Write(const WriteOptions& options, WriteBatch* updates) {
  Writer w(&mutex_);
  w.batch = updates;
  w.sync = options.sync;
  w.done = false;

  MutexLock l(&mutex_);
  writers_.push_back(&w);
  while (!w.done && &w != writers_.front()) {
    w.cv.Wait();
  }
  if (w.done) {
    return w.status;
  }

  // May temporarily unlock and wait.
  Status status = MakeRoomForWrite(updates == nullptr);
  uint64_t last_sequence = versions_->LastSequence();
  Writer* last_writer = &w;
  if (status.ok() && updates != nullptr) {  // nullptr batch is for compactions
    WriteBatch* write_batch = BuildBatchGroup(&last_writer);
    WriteBatchInternal::SetSequence(write_batch, last_sequence + 1);
    last_sequence += WriteBatchInternal::Count(write_batch);

    // Add to log and apply to memtable.  We can release the lock
    // during this phase since &w is currently responsible for logging
    // and protects against concurrent loggers and concurrent writes
    // into mem_.
    {
      mutex_.Unlock();
      status = log_->AddRecord(WriteBatchInternal::Contents(write_batch));
      bool sync_error = false;
      if (status.ok() && options.sync) {
        status = logfile_->Sync();
        if (!status.ok()) {
          sync_error = true;
        }
      }
      if (status.ok()) {
        status = WriteBatchInternal::InsertInto(write_batch, mem_);
      }
      mutex_.Lock();
      if (sync_error) {
        // The state of the log file is indeterminate: the log record we
        // just added may or may not show up when the DB is re-opened.
        // So we force the DB into a mode where all future writes fail.
        RecordBackgroundError(status);
      }
    }
    if (write_batch == tmp_batch_) tmp_batch_->Clear();

    versions_->SetLastSequence(last_sequence);
  }

  while (true) {
    Writer* ready = writers_.front();
    writers_.pop_front();
    if (ready != &w) {
      ready->status = status;
      ready->done = true;
      ready->cv.Signal();
    }
    if (ready == last_writer) break;
  }

  // Notify new head of write queue
  if (!writers_.empty()) {
    writers_.front()->cv.Signal();
  }

  return status;
}

// REQUIRES: Writer list must be non-empty
// REQUIRES: First writer must have a non-null batch
WriteBatch* DBImpl::BuildBatchGroup(Writer** last_writer) {
  mutex_.AssertHeld();
  assert(!writers_.empty());
  Writer* first = writers_.front();
  WriteBatch* result = first->batch;
  assert(result != nullptr);

  size_t size = WriteBatchInternal::ByteSize(first->batch);

  // Allow the group to grow up to a maximum size, but if the
  // original write is small, limit the growth so we do not slow
  // down the small write too much.
  size_t max_size = 1 << 20;
  if (size <= (128 << 10)) {
    max_size = size + (128 << 10);
  }

  *last_writer = first;
  std::deque<Writer*>::iterator iter = writers_.begin();
  ++iter;  // Advance past "first"
  for (; iter != writers_.end(); ++iter) {
    Writer* w = *iter;
    if (w->sync && !first->sync) {
      // Do not include a sync write into a batch handled by a non-sync write.
      break;
    }

    if (w->batch != nullptr) {
      size += WriteBatchInternal::ByteSize(w->batch);
      if (size > max_size) {
        // Do not make batch too big
        break;
      }

      // Append to *result
      if (result == first->batch) {
        // Switch to temporary batch instead of disturbing caller's batch
        result = tmp_batch_;
        assert(WriteBatchInternal::Count(result) == 0);
        WriteBatchInternal::Append(result, first->batch);
      }
      WriteBatchInternal::Append(result, w->batch);
    }
    *last_writer = w;
  }
  return result;
}

// REQUIRES: mutex_ is held
// REQUIRES: this thread is currently at the front of the writer queue
Status DBImpl::MakeRoomForWrite(bool force) {
  mutex_.AssertHeld();
  assert(!writers_.empty());
  bool allow_delay = !force;
  Status s;
  while (true) {
    if (!bg_error_.ok()) {
      // Yield previous error
      s = bg_error_;
      break;
    } else if (allow_delay && versions_->NumLevelFiles(0) >=
                                  config::kL0_SlowdownWritesTrigger) {
      // We are getting close to hitting a hard limit on the number of
      // L0 files.  Rather than delaying a single write by several
      // seconds when we hit the hard limit, start delaying each
      // individual write by 1ms to reduce latency variance.  Also,
      // this delay hands over some CPU to the compaction thread in
      // case it is sharing the same core as the writer.
      mutex_.Unlock();
      env_->SleepForMicroseconds(1000);
      allow_delay = false;  // Do not delay a single write more than once
      mutex_.Lock();
    } else if (!force &&
               (mem_->ApproximateMemoryUsage() <= options_.write_buffer_size)) {
      // There is room in current memtable
      break;
    } else if (imm_ != nullptr) {
      // We have filled up the current memtable, but the previous
      // one is still being compacted, so we wait.
      Log(options_.info_log, "Current memtable full; waiting...\n");
      background_work_finished_signal_.Wait();
    } else if (versions_->NumLevelFiles(0) >= config::kL0_StopWritesTrigger) {
      // There are too many level-0 files.
      Log(options_.info_log, "Too many L0 files; waiting...\n");
      background_work_finished_signal_.Wait();
    } else {
      // Attempt to switch to a new memtable and trigger compaction of old
      assert(versions_->PrevLogNumber() == 0);
      uint64_t new_log_number = versions_->NewFileNumber();
      WritableFile* lfile = nullptr;
      s = env_->NewWritableFile(LogFileName(dbname_, new_log_number), &lfile);
      if (!s.ok()) {
        // Avoid chewing through file number space in a tight loop.
        versions_->ReuseFileNumber(new_log_number);
        break;
      }

      delete log_;

      s = logfile_->Close();
      if (!s.ok()) {
        // We may have lost some data written to the previous log file.
        // Switch to the new log file anyway, but record as a background
        // error so we do not attempt any more writes.
        //
        // We could perhaps attempt to save the memtable corresponding
        // to log file and suppress the error if that works, but that
        // would add more complexity in a critical code path.
        RecordBackgroundError(s);
      }
      delete logfile_;

      logfile_ = lfile;
      logfile_number_ = new_log_number;
      log_ = new log::Writer(lfile);
      imm_ = mem_;
      has_imm_.store(true, std::memory_order_release);
      mem_ = new MemTable(internal_comparator_);
      mem_->Ref();
      force = false;  // Do not force another compaction if have room
      MaybeScheduleCompaction();
    }
  }
  return s;
}

bool DBImpl::GetProperty(const Slice& property, std::string* value) {
  value->clear();

  MutexLock l(&mutex_);
  Slice in = property;
  Slice prefix("leveldb.");
  if (!in.starts_with(prefix)) return false;
  in.remove_prefix(prefix.size());

  if (in.starts_with("num-files-at-level")) {
    in.remove_prefix(strlen("num-files-at-level"));
    uint64_t level;
    bool ok = ConsumeDecimalNumber(&in, &level) && in.empty();
    if (!ok || level >= config::kNumLevels) {
      return false;
    } else {
      char buf[100];
      std::snprintf(buf, sizeof(buf), "%d",
                    versions_->NumLevelFiles(static_cast<int>(level)));
      *value = buf;
      return true;
    }
  } else if (in == "stats") {
    char buf[200];
    std::snprintf(buf, sizeof(buf),
                  "                               Compactions\n"
                  "Level  Files Size(MB) Time(sec) Read(MB) Write(MB)\n"
                  "--------------------------------------------------\n");
    value->append(buf);
    for (int level = 0; level < config::kNumLevels; level++) {
      int files = versions_->NumLevelFiles(level);
      if (stats_[level].micros > 0 || files > 0) {
        std::snprintf(buf, sizeof(buf), "%3d %8d %8.0f %9.0f %8.0f %9.0f\n",
                      level, files, versions_->NumLevelBytes(level) / 1048576.0,
                      stats_[level].micros / 1e6,
                      stats_[level].bytes_read / 1048576.0,
                      stats_[level].bytes_written / 1048576.0);
        value->append(buf);
      }
    }
    return true;
  } else if (in == "sstables") {
    *value = versions_->current()->DebugString();
    return true;
  } else if (in == "approximate-memory-usage") {
    size_t total_usage = options_.block_cache->TotalCharge();
    if (mem_) {
      total_usage += mem_->ApproximateMemoryUsage();
    }
    if (imm_) {
      total_usage += imm_->ApproximateMemoryUsage();
    }
    char buf[50];
    std::snprintf(buf, sizeof(buf), "%llu",
                  static_cast<unsigned long long>(total_usage));
    value->append(buf);
    return true;
  }

  return false;
}

void DBImpl::GetApproximateSizes(const Range* range, int n, uint64_t* sizes) {
  // TODO(opt): better implementation
  MutexLock l(&mutex_);
  Version* v = versions_->current();
  v->Ref();

  for (int i = 0; i < n; i++) {
    // Convert user_key into a corresponding internal key.
    InternalKey k1(range[i].start, kMaxSequenceNumber, kValueTypeForSeek);
    InternalKey k2(range[i].limit, kMaxSequenceNumber, kValueTypeForSeek);
    uint64_t start = versions_->ApproximateOffsetOf(v, k1);
    uint64_t limit = versions_->ApproximateOffsetOf(v, k2);
    sizes[i] = (limit >= start ? limit - start : 0);
  }

  v->Unref();
}

// Default implementations of convenience methods that subclasses of DB
// can call if they wish
Status DB::Put(const WriteOptions& opt, const Slice& key, const Slice& value) {
  WriteBatch batch;
  batch.Put(key, value);
  return Write(opt, &batch);
}

Status DB::Delete(const WriteOptions& opt, const Slice& key) {
  WriteBatch batch;
  batch.Delete(key);
  return Write(opt, &batch);
}

DB::~DB() = default;

Status DB::Open(const Options& options, const std::string& dbname, DB** dbptr) {
  *dbptr = nullptr;

  DBImpl* impl = new DBImpl(options, dbname);
  impl->mutex_.Lock();
  VersionEdit edit;
  // Recover handles create_if_missing, error_if_exists
  bool save_manifest = false;
  Status s = impl->Recover(&edit, &save_manifest);
  if (s.ok() && impl->mem_ == nullptr) {
    // Create new log and a corresponding memtable.
    uint64_t new_log_number = impl->versions_->NewFileNumber();
    WritableFile* lfile;
    s = options.env->NewWritableFile(LogFileName(dbname, new_log_number),
                                     &lfile);
    if (s.ok()) {
      edit.SetLogNumber(new_log_number);
      impl->logfile_ = lfile;
      impl->logfile_number_ = new_log_number;
      impl->log_ = new log::Writer(lfile);
      impl->mem_ = new MemTable(impl->internal_comparator_);
      impl->mem_->Ref();
    }
  }
  if (s.ok() && save_manifest) {
    edit.SetPrevLogNumber(0);  // No older logs needed after recovery.
    edit.SetLogNumber(impl->logfile_number_);
    s = impl->versions_->LogAndApply(&edit, &impl->mutex_);
  }
  if (s.ok()) {
    impl->RemoveObsoleteFiles();
    impl->MaybeScheduleCompaction();
  }
  impl->mutex_.Unlock();
  if (s.ok()) {
    assert(impl->mem_ != nullptr);
#ifdef LEVELDB_GPU_COMPACTION
    if (options.compaction_backend == kCompactionGPU) {
      // Pin the output staging slots here: the first compaction would otherwise
      // spend the whole pinning cost on the write path.
      gpuenc::WarmupSlots(48u << 20);
      size_t budget = options.gpu_memory_budget_bytes;
      if (const char* mb = std::getenv("LEVELDB_GPU_BUDGET_MB")) {
        budget = static_cast<size_t>(std::strtoul(mb, nullptr, 10)) << 20;
      }
      gpu_merge::SetMemoryBudget(budget);
    }
#endif
    *dbptr = impl;
  } else {
    delete impl;
  }
  return s;
}

Snapshot::~Snapshot() = default;

Status DestroyDB(const std::string& dbname, const Options& options) {
  Env* env = options.env;
  std::vector<std::string> filenames;
  Status result = env->GetChildren(dbname, &filenames);
  if (!result.ok()) {
    // Ignore error in case directory does not exist
    return Status::OK();
  }

  FileLock* lock;
  const std::string lockname = LockFileName(dbname);
  result = env->LockFile(lockname, &lock);
  if (result.ok()) {
    uint64_t number;
    FileType type;
    for (size_t i = 0; i < filenames.size(); i++) {
      if (ParseFileName(filenames[i], &number, &type) &&
          type != kDBLockFile) {  // Lock file will be deleted at end
        Status del = env->RemoveFile(dbname + "/" + filenames[i]);
        if (result.ok() && !del.ok()) {
          result = del;
        }
      }
    }
    env->UnlockFile(lock);  // Ignore error since state is already gone
    env->RemoveFile(lockname);
    env->RemoveDir(dbname);  // Ignore error in case dir contains other files
  }
  return result;
}

}  // namespace leveldb
