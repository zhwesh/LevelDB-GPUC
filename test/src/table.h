#ifndef LEVELDB_TEST_TABLE_H_
#define LEVELDB_TEST_TABLE_H_

#include <cstdio>
#include <string>
#include <vector>

namespace testfmt {

// 计算UTF-8文本的终端显示宽度，中日韩字符按两列计算。
inline int DisplayWidth(const std::string& text) {
    int width = 0;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            width += 1;
            i += 1;
        } else if ((c & 0xE0) == 0xC0) {
            width += 1;
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            width += 2;
            i += 3;
        } else {
            width += 2;
            i += 4;
        }
    }
    return width;
}

// 在文本左侧补充空格至指定显示宽度。
inline std::string PadLeft(const std::string& text, int width) {
    std::string out;
    for (int w = DisplayWidth(text); w < width; ++w) out.push_back(' ');
    return out + text;
}

// 在文本右侧补充空格至指定显示宽度。
inline std::string PadRight(const std::string& text, int width) {
    std::string out = text;
    for (int w = DisplayWidth(text); w < width; ++w) out.push_back(' ');
    return out;
}

// 将浮点数格式化为定长小数文本。
inline std::string Num(double value, int digits = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return std::string(buf);
}

// 输出一行表格，列号不小于firstRight的单元格右对齐。
inline void Row(const std::vector<std::string>& cells, const std::vector<int>& widths,
                size_t firstRight) {
    std::string line;
    for (size_t i = 0; i < cells.size(); ++i) {
        line += (i >= firstRight) ? PadLeft(cells[i], widths[i]) : PadRight(cells[i], widths[i]);
        if (i + 1 != cells.size()) line += "  ";
    }
    std::printf("%s\n", line.c_str());
}

// 输出与列宽等长的分隔线。
inline void Rule(const std::vector<int>& widths) {
    int total = 2 * static_cast<int>(widths.size() - 1);
    for (size_t i = 0; i < widths.size(); ++i) total += widths[i];
    std::printf("%s\n", std::string(static_cast<size_t>(total), '-').c_str());
}

}  // namespace testfmt

#endif  // LEVELDB_TEST_TABLE_H_
