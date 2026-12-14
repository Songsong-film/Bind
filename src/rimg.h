// rimg.h - 플러그인 -> 프로파일러 프레임 교환 형식 (half RGBA, 위에서 아래로) + key=value 설정 파일
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <sstream>
namespace nr {
inline uint16_t f2h(float f) {
  uint32_t x; std::memcpy(&x, &f, 4); uint32_t sign = (x >> 16) & 0x8000; int e = (int)((x >> 23) & 0xFF) - 127 + 15; uint32_t m = x & 0x7FFFFF;
  if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00 | (m ? 0x200 : 0));      // inf/nan
  if (e >= 31) return (uint16_t)(sign | 0x7BFF);                                            // overflow -> max
  if (e <= 0) { if (e < -10) return (uint16_t)sign; m |= 0x800000; int sh = 14 - e; uint32_t r = (m + (1u << (sh - 1))) >> sh; return (uint16_t)(sign | r); }
  uint32_t r = ((uint32_t)e << 10) | (m >> 13); if (m & 0x1000) ++r; return (uint16_t)(sign | r);
}
inline float h2f(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16; uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF, x;
  if (e == 0) { if (m == 0) x = sign; else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3FF; x = sign | ((e + 112) << 23) | (m << 13); } }
  else if (e == 31) x = sign | 0x7F800000 | (m << 13);
  else x = sign | ((e + 112) << 23) | (m << 13);
  float f; std::memcpy(&f, &x, 4); return f;
}
struct RimgHeader { char magic[4]; uint32_t version, w, h, fmt, flags; };   // 24 bytes, fmt 1 = half RGBA

// 호스트 RGBA float 이미지(원점 좌하단, rowBytes 부호 가능)의 영역 [rx1,rx2)x[ry1,ry2)를 위에서 아래로 half 로 저장
inline bool write_rimg(const std::string& path, const void* data, int rowBytes, int bx1, int by1, int rx1, int ry1, int rx2, int ry2, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "wb"); if (!f) { err = "cannot write " + path; return false; }
  RimgHeader hd; std::memcpy(hd.magic, "RIMG", 4); hd.version = 1; hd.w = rx2 - rx1; hd.h = ry2 - ry1; hd.fmt = 1; hd.flags = 1;
  std::fwrite(&hd, sizeof(hd), 1, f);
  std::vector<uint16_t> row((size_t)hd.w * 4);
  for (int r = 0; r < (int)hd.h; ++r) {
    int y = ry2 - 1 - r;
    const float* p = (const float*)((const char*)data + (long long)(y - by1) * rowBytes) + 4 * (long long)(rx1 - bx1);
    for (size_t i = 0; i < row.size(); ++i) row[i] = f2h(p[i]);
    std::fwrite(row.data(), 2, row.size(), f);
  }
  std::fclose(f); return true;
}
inline bool read_rimg(const std::string& path, int& w, int& h, std::vector<float>& rgba, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb"); if (!f) { err = "cannot open " + path; return false; }
  RimgHeader hd; if (std::fread(&hd, sizeof(hd), 1, f) != 1 || std::memcmp(hd.magic, "RIMG", 4) != 0 || hd.fmt != 1) { std::fclose(f); err = "bad rimg " + path; return false; }
  if (hd.w == 0 || hd.h == 0 || hd.w > 65536 || hd.h > 65536) { std::fclose(f); err = "bad size in " + path; return false; }   // 손상된 파일로 거대한 버퍼를 잡지 않도록
  w = (int)hd.w; h = (int)hd.h; rgba.resize((size_t)w * h * 4);
  std::vector<uint16_t> row((size_t)w * 4);
  for (int y = 0; y < h; ++y) { if (std::fread(row.data(), 2, row.size(), f) != row.size()) { std::fclose(f); err = "truncated " + path; return false; }
    for (size_t i = 0; i < row.size(); ++i) rgba[(size_t)y * w * 4 + i] = h2f(row[i]); }
  std::fclose(f); return true;
}

typedef std::map<std::string, std::string> KV;
inline KV read_kv(const std::string& path) {
  KV kv; FILE* f = std::fopen(path.c_str(), "rb"); if (!f) return kv; std::string s; char buf[4096]; size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { s.append(buf, n); }
  std::fclose(f);
  std::istringstream is(s); std::string line;
  while (std::getline(is, line)) { if (!line.empty() && line.back() == '\r') line.pop_back(); size_t e = line.find('='); if (e != std::string::npos && line[0] != '#') kv[line.substr(0, e)] = line.substr(e + 1); }
  return kv;
}
inline bool write_kv(const std::string& path, const KV& kv) {
  FILE* f = std::fopen(path.c_str(), "wb"); if (!f) return false; for (auto& p : kv) std::fprintf(f, "%s=%s\n", p.first.c_str(), p.second.c_str()); std::fclose(f); return true;
}
inline double kv_d(const KV& kv, const char* k, double def) { auto it = kv.find(k); if (it == kv.end() || it->second.empty()) return def; try { return std::stod(it->second); } catch (...) { return def; } }
inline std::vector<float> kv_floats(const KV& kv, const char* k) {
  std::vector<float> v; auto it = kv.find(k); if (it == kv.end()) return v; std::istringstream is(it->second); float x; while (is >> x) v.push_back(x); return v;
}
inline std::string floats_to_str(const float* p, int n) { std::string s; char b[48]; for (int i = 0; i < n; ++i) { std::snprintf(b, sizeof b, "%s%.7g", i ? " " : "", p[i]); s += b; } return s; }
}  // namespace nr
