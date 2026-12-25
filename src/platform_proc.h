// platform_proc.h - 플러그인 모듈 위치 찾기, 세션 폴더, 외부 프로세스(프로파일러) 실행
#pragma once
#include <cerrno>
#include <string>
#include <vector>
#include <cstdlib>
#include <functional>
#include <thread>
#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #define NOMINMAX
  #include <windows.h>
#else
  #include <dlfcn.h>
  #include <spawn.h>
  #include <unistd.h>
  #include <sys/wait.h>
  #include <sys/stat.h>
  extern char** environ;
#endif
namespace nr {
#if defined(_WIN32)
inline std::wstring widen(const std::string& s) { if (s.empty()) return L""; int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0); std::wstring w(n, L'\0'); MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n); w.resize(n - 1); return w; }
inline std::string narrow(const std::wstring& w) { if (w.empty()) return ""; int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr); std::string s(n, '\0'); WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr); s.resize(n - 1); return s; }
#endif
// 이 함수가 속한 모듈(.ofx)이 있는 폴더
inline std::string module_dir(const void* anchor) {
#if defined(_WIN32)
  HMODULE h = nullptr; wchar_t buf[MAX_PATH * 2] = {};
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)anchor, &h)) return "";
  GetModuleFileNameW(h, buf, (DWORD)(sizeof(buf) / sizeof(buf[0]))); std::string p = narrow(buf); size_t k = p.find_last_of("\\/"); return k == std::string::npos ? "" : p.substr(0, k);
#else
  Dl_info info; if (!dladdr(anchor, &info) || !info.dli_fname) return ""; std::string p = info.dli_fname; size_t k = p.find_last_of('/'); return k == std::string::npos ? "" : p.substr(0, k);
#endif
}
// 모든 사용자가 쓸 수 있고 ASCII 인 세션 폴더 (사용자 이름에 비ASCII 문자가 있어도 안전)
inline std::string session_dir() {
#if defined(_WIN32)
  const char* pub = std::getenv("PUBLIC"); return std::string(pub ? pub : "C:\\Users\\Public") + "\\Bind\\session";
#else
  return "/tmp/Bind-" + std::to_string((long)getuid()) + "/session";
#endif
}
inline bool file_exists(const std::string& p) {
#if defined(_WIN32)
  return GetFileAttributesW(widen(p).c_str()) != INVALID_FILE_ATTRIBUTES;
#else
  return access(p.c_str(), F_OK) == 0;
#endif
}
// 세션 폴더는 같은 사용자의 플러그인/프로파일러만 읽고 쓴다(POSIX 0700)
inline void make_dirs(const std::string& p) {
#if defined(_WIN32)
  std::wstring w = widen(p); for (size_t i = 3; i < w.size(); ++i) if (w[i] == L'\\') { w[i] = 0; CreateDirectoryW(w.c_str(), nullptr); w[i] = L'\\'; } CreateDirectoryW(w.c_str(), nullptr);
#else
  std::string cur; for (size_t i = 0; i <= p.size(); ++i) { if (i == p.size() || p[i] == '/') { if (!cur.empty()) { std::string d = cur; mkdir(d.c_str(), 0700); } } if (i < p.size()) cur += p[i]; }
#endif
}
inline void remove_file(const std::string& p) {
#if defined(_WIN32)
  DeleteFileW(widen(p).c_str());
#else
  unlink(p.c_str());
#endif
}
inline bool launch_process(const std::string& exe, const std::string& arg, std::string& err) {
#if defined(_WIN32)
  std::wstring cmd = L"\"" + widen(exe) + L"\" \"" + widen(arg) + L"\""; STARTUPINFOW si; ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si); PROCESS_INFORMATION pi; ZeroMemory(&pi, sizeof(pi));
  if (!CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) { err = "CreateProcess failed (" + std::to_string(GetLastError()) + ")"; return false; }
  CloseHandle(pi.hThread); CloseHandle(pi.hProcess); return true;
#else
  pid_t pid; char* argv[] = { (char*)exe.c_str(), (char*)arg.c_str(), nullptr };
  int rc = posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv, environ); if (rc != 0) { err = "posix_spawn failed (" + std::to_string(rc) + ")"; return false; }
  std::thread([pid] { int st; waitpid(pid, &st, 0); }).detach(); return true;
#endif
}
// 오래 걸리는 일을 하는 동안 호스트 창이 "응답 없음"으로 바뀌지 않게 한다. 메시지 큐를 확인만 하고 처리하지 않으므로 재진입이 없다.
inline void keep_responsive() {
#if defined(_WIN32)
  MSG msg; PeekMessageW(&msg, nullptr, 0, 0, PM_NOREMOVE);
#endif
}
// poll: 기다리는 동안 약 0.1초마다 부른다 (프로파일러 창의 요청 처리).
// 프로세스를 실행하고 끝날 때까지 기다린다 (프로파일러를 모달 창처럼 쓰기 위해).
// Windows: 기다리는 동안 메시지 큐를 확인만 해서(PM_NOREMOVE) 호스트 창이 "응답 없음"으로 바뀌지 않게 한다. 메시지는 처리하지 않으므로 재진입이 없다.
inline bool run_process_wait(const std::string& exe, const std::string& arg, std::string& err, int* exitCode = nullptr, const std::function<void()>& poll = nullptr) {
#if defined(_WIN32)
  std::wstring cmd = L"\"" + widen(exe) + L"\" \"" + widen(arg) + L"\""; STARTUPINFOW si; ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si); PROCESS_INFORMATION pi; ZeroMemory(&pi, sizeof(pi));
  AllowSetForegroundWindow(ASFW_ANY);
  if (!CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) { err = "CreateProcess failed (" + std::to_string(GetLastError()) + ")"; return false; }
  CloseHandle(pi.hThread);
  for (;;) { DWORD r = WaitForSingleObject(pi.hProcess, 100); if (r != WAIT_TIMEOUT) break; keep_responsive(); if (poll) poll(); }
  { DWORD ec = 0; if (GetExitCodeProcess(pi.hProcess, &ec) && exitCode) *exitCode = (int)ec; }
  CloseHandle(pi.hProcess); return true;
#else
  pid_t pid; char* argv[] = { (char*)exe.c_str(), (char*)arg.c_str(), nullptr };
  int rc = posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv, environ); if (rc != 0) { err = "posix_spawn failed (" + std::to_string(rc) + ")"; return false; }
  int st = 0;
  for (;;) { pid_t r = waitpid(pid, &st, poll ? WNOHANG : 0); if (r == pid || (r < 0 && errno != EINTR)) break; if (r == 0) { poll(); usleep(100000); } }
  if (exitCode) *exitCode = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  return true;
#endif
}
}  // namespace nr
