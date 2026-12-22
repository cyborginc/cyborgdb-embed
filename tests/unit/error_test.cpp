// Exercises the paths that return a failure.
//
// The happy path is covered by the golden test, which needs the network and a
// model. These cases need neither: every failure is provoked from local state,
// so they run anywhere and cost milliseconds.

#include <cyborgdb_embed/embed.hpp>

#include <cstdio>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace embed = cyborgdb::embed;
namespace fs = std::filesystem;

namespace {

int failures = 0;
int checks = 0;

void expect(bool condition, const char* what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::printf("  FAIL  %s\n", what);
  }
}

void expect_code(const embed::Status& status, embed::StatusCode want, const char* what) {
  ++checks;
  if (status.code != want) {
    ++failures;
    std::printf("  FAIL  %s: got code %d (%s)\n", what, static_cast<int>(status.code),
                status.message.c_str());
  }
}

// Serves model files over file:// so download failures, digest mismatches and
// offline behaviour can be provoked without a network or a real endpoint.
std::string fake_endpoint(const fs::path& root, const embed::ModelInfo& info,
                          const std::string& graph_contents) {
  const fs::path dir = root / std::string(info.name) / "resolve" /
                       std::string(info.revision) / "onnx";
  fs::create_directories(dir);
  std::ofstream(dir / "model.onnx") << graph_contents;
  return "file://" + root.string();
}

void registry_lookups() {
  std::size_t count = 0;
  const embed::ModelInfo* models = embed::supported_models(count);
  expect(count > 0, "registry is not empty");
  expect(models != nullptr, "registry table is non-null");

  for (std::size_t i = 0; i < count; ++i) {
    expect(!models[i].name.empty(), "every model has a name");
    expect(!models[i].revision.empty(), "every model is pinned to a revision");
    expect(models[i].dimension > 0, "every model has a dimension");
    expect(models[i].max_seq_length > 0, "every model has a sequence limit");
    const embed::ModelInfo& found = embed::info(models[i].id);
    expect(found.id == models[i].id, "info() round-trips every id");

    embed::ModelId by_name{};
    expect(embed::find_model(models[i].name, by_name).ok() && by_name == models[i].id,
           "find_model() resolves every upstream name");
  }
}

void name_lookups() {
  embed::ModelId id{};
  expect(embed::find_model("all-MiniLM-L6-v2", id).ok() &&
             id == embed::ModelId::AllMiniLmL6V2,
         "a bare name resolves under sentence-transformers/");
  expect(embed::find_model("all-Mpnet-base-v2", id).ok() &&
             id == embed::ModelId::AllMpnetBaseV2,
         "a bare name matches regardless of case");
  expect(embed::find_model("baai/BGE-small-en-v1.5", id).ok() &&
             id == embed::ModelId::BgeSmallEnV15,
         "a full name matches regardless of case");

  const embed::Status unknown = embed::find_model("not-a-model", id);
  expect_code(unknown, embed::StatusCode::InvalidArgument, "an unknown name");
  expect(unknown.message.find("sentence-transformers/all-MiniLM-L6-v2") != std::string::npos,
         "an unknown name lists the supported models");
  expect(unknown.message.find("hosted") == std::string::npos,
         "an unknown name is not called hosted");

  for (const char* hosted : {"text-embedding-ada-002", "text-embedding-3-small",
                             "text-embedding-3-large", "openai/text-embedding-3-small"}) {
    const embed::Status status = embed::find_model(hosted, id);
    expect_code(status, embed::StatusCode::InvalidArgument, hosted);
    expect(status.message.find("hosted API model, not supported") != std::string::npos,
           "a hosted model gets its own message");
  }
  expect_code(embed::find_model("", id), embed::StatusCode::InvalidArgument, "an empty name");
}

void status_helpers() {
  const embed::Status ok;
  expect(ok.ok(), "default status is ok");
  expect(static_cast<bool>(ok), "ok status converts to true");

  const embed::Status bad{embed::StatusCode::InvalidArgument, "nope"};
  expect(!bad.ok(), "error status is not ok");
  expect(!static_cast<bool>(bad), "error status converts to false");
  expect(bad.message == "nope", "message survives");
}

void capabilities() {
  expect(embed::provider_available(embed::Provider::CPU), "CPU is available");
  expect(embed::precision_available(embed::ModelId::BgeSmallEnV15, embed::Precision::Fp32),
         "fp32 is available");
  expect(!embed::precision_available(embed::ModelId::BgeSmallEnV15, embed::Precision::Int8),
         "int8 is not");
  expect(!embed::precision_available(embed::ModelId::BgeSmallEnV15, embed::Precision::Fp16),
         "fp16 is not");
  expect(!embed::runtime_version().empty(), "runtime reports a version");
}

void unopened_embedder() {
  embed::Embedder model;
  expect(!model.valid(), "a default embedder is not valid");
  expect(model.dimension() == 0, "an unopened embedder has no dimension");
  expect(model.identity().model.empty(), "an unopened embedder has no identity");

  std::vector<float> out(16);
  const std::string_view text = "hello";
  expect_code(model.embed_documents(&text, 1, out.data(), out.size()),
              embed::StatusCode::InvalidArgument, "embed_documents before open");
  expect_code(model.embed_queries(&text, 1, out.data(), out.size()),
              embed::StatusCode::InvalidArgument, "embed_queries before open");

  embed::Embedder copy = model;
  expect(!copy.valid(), "a copy of an unopened embedder is not valid");
  embed::Embedder moved = std::move(copy);
  expect(!moved.valid(), "a moved-from unopened embedder is not valid");
}

void invalid_options() {
  embed::Embedder model;

  expect_code(embed::configure_runtime({0}), embed::StatusCode::InvalidArgument,
              "threads = 0");
  expect_code(embed::configure_runtime({-4}), embed::StatusCode::InvalidArgument,
              "negative threads");

  embed::Options quantised;
  quantised.precision = embed::Precision::Int8;
  expect_code(embed::open(embed::ModelId::BgeSmallEnV15, quantised, model),
              embed::StatusCode::PrecisionUnavailable, "int8 is rejected, not approximated");

  expect(!model.valid(), "a failed open leaves the embedder unopened");
  expect(embed::loaded_models().empty(), "a failed open caches nothing");
}

void unknown_model() {
  // Unreachable through the enum, but a caller can cast an arbitrary value into
  // it, and that must be rejected rather than indexed out of bounds.
  embed::Embedder model;
  expect_code(embed::open(static_cast<embed::ModelId>(9999), {}, model),
              embed::StatusCode::InvalidArgument, "an unknown model id");
}

void handle_assignment() {
  embed::Embedder a;
  embed::Embedder b;
  b = a;
  expect(!b.valid(), "copy assignment of an unopened handle");
  b = std::move(a);
  expect(!b.valid(), "move assignment of an unopened handle");
}

void default_cache_location() {
  // With no explicit directory the cache follows the environment, and an
  // unwritable location must fail rather than silently choosing another.
  const char* previous = std::getenv("CYBORGDB_EMBED_CACHE");
  const std::string saved = previous != nullptr ? previous : "";
  ::unsetenv("CYBORGDB_EMBED_CACHE");
  ::setenv("XDG_CACHE_HOME", "/proc/nonexistent-and-unwritable", 1);

  embed::CacheConfig config;
  config.offline = false;
  config.endpoint = "file:///nonexistent";
  embed::configure_cache(config);

  embed::Embedder model;
  const embed::Status status = embed::open(embed::ModelId::BgeSmallEnV15, {}, model);
  expect(!status.ok(), "an unusable default cache directory fails");

  ::unsetenv("XDG_CACHE_HOME");
  if (!saved.empty()) ::setenv("CYBORGDB_EMBED_CACHE", saved.c_str(), 1);
}

void offline_miss(const fs::path& scratch) {
  embed::CacheConfig config;
  config.cache_dir = (scratch / "empty").string();
  config.offline = true;
  embed::configure_cache(config);

  embed::Embedder model;
  expect_code(embed::open(embed::ModelId::BgeSmallEnV15, {}, model),
              embed::StatusCode::NotCached, "offline with an empty cache");
}

void download_failure(const fs::path& scratch) {
  embed::CacheConfig config;
  config.cache_dir = (scratch / "download").string();
  config.endpoint = "file://" + (scratch / "nothing-here").string();
  embed::configure_cache(config);

  embed::Embedder model;
  expect_code(embed::open(embed::ModelId::BgeSmallEnV15, {}, model),
              embed::StatusCode::DownloadFailed, "endpoint serves nothing");
}

// A mirror's credentials go in its URL, and the message goes to logs and callers.
void download_failure_hides_credentials(const fs::path& scratch) {
  embed::CacheConfig config;
  config.cache_dir = (scratch / "credentials").string();
  config.endpoint = "file://someone:p@ssword@localhost/nothing-here";
  embed::configure_cache(config);

  embed::Embedder model;
  const embed::Status status = embed::open(embed::ModelId::BgeSmallEnV15, {}, model);
  expect_code(status, embed::StatusCode::DownloadFailed, "endpoint with credentials serves nothing");
  expect(status.message.find("someone") == std::string::npos &&
             status.message.find("ssword") == std::string::npos,
         "the message leaves out the credentials");
  expect(status.message.find("file://localhost/nothing-here/") != std::string::npos,
         "the message still has the rest of the URL");
}

void digest_mismatch(const fs::path& scratch) {
  const embed::ModelInfo& info = embed::info(embed::ModelId::BgeSmallEnV15);
  const fs::path served = scratch / "wrong-bytes";

  embed::CacheConfig config;
  config.cache_dir = (scratch / "mismatch").string();
  config.endpoint = fake_endpoint(served, info, "this is not an onnx graph");
  embed::configure_cache(config);

  embed::Embedder model;
  const embed::Status status = embed::open(embed::ModelId::BgeSmallEnV15, {}, model);
  expect_code(status, embed::StatusCode::DigestMismatch, "served file fails verification");

  // A file that failed verification must not be left behind looking cached.
  const fs::path cached = fs::path(config.cache_dir) / "BAAI_bge-small-en-v1.5" /
                          std::string(info.revision) / "model.onnx";
  expect(!fs::exists(cached), "a mismatched download is discarded");
}

// Processes sharing a cache (parallel test runners) fetch the same file at
// once. A fetch must download into a temporary file of its own: with a shared
// name, one process truncated, renamed or deleted another's half-written copy,
// and that one then failed verification or could not read its download.
void foreign_partial(const fs::path& scratch) {
  const embed::ModelInfo& info = embed::info(embed::ModelId::BgeSmallEnV15);
  embed::CacheConfig config;
  config.cache_dir = (scratch / "foreign").string();
  config.endpoint = fake_endpoint(scratch / "foreign-served", info, "this is not an onnx graph");
  embed::configure_cache(config);

  const fs::path dir = fs::path(config.cache_dir) / "BAAI_bge-small-en-v1.5" / std::string(info.revision);
  fs::create_directories(dir);
  const fs::path theirs = dir / "model.onnx.partial";
  std::ofstream(theirs) << "another process is still downloading this";

  embed::Embedder model;
  expect_code(embed::open(embed::ModelId::BgeSmallEnV15, {}, model), embed::StatusCode::DigestMismatch,
              "the fetch verifies its own download");
  std::ifstream in(theirs);
  std::string left;
  std::getline(in, left);
  expect(left == "another process is still downloading this", "another process's download is left alone");
}

// A cached file is not re-verified on use: digests are checked when a file is
// downloaded, not on every open. So corruption after the fact has to surface as
// a clean failure rather than a crash or a plausible vector.
fs::path seed_cache(const fs::path& cache, const embed::ModelInfo& info) {
  const fs::path dir = fs::path(cache) / "BAAI_bge-small-en-v1.5" /
                       std::string(info.revision);
  fs::create_directories(dir);
  return dir;
}

// The tokenizer is loaded before the graph, so each test corrupts one file and
// copies the other intact; otherwise the first failure masks the second.
void corrupt_graph(const fs::path& scratch, const fs::path& real_tokenizer) {
  if (real_tokenizer.empty()) return;
  const embed::ModelInfo& info = embed::info(embed::ModelId::BgeSmallEnV15);
  const fs::path cache = scratch / "corrupt-graph";
  const fs::path dir = seed_cache(cache, info);
  std::ofstream(dir / "model.onnx") << "not a protobuf";
  fs::copy_file(real_tokenizer, dir / "tokenizer.json",
                fs::copy_options::overwrite_existing);

  embed::CacheConfig config;
  config.cache_dir = cache.string();
  config.offline = true;
  embed::configure_cache(config);

  embed::Embedder model;
  expect_code(embed::open(embed::ModelId::BgeSmallEnV15, {}, model),
              embed::StatusCode::ModelLoadFailed, "a corrupt graph in the cache");
  expect(!model.valid(), "a failed load leaves the handle unopened");
}

void corrupt_tokenizer(const fs::path& scratch, const fs::path& real_graph) {
  if (real_graph.empty()) return;  // nothing cached to copy; covered elsewhere
  const embed::ModelInfo& info = embed::info(embed::ModelId::BgeSmallEnV15);
  const fs::path cache = scratch / "corrupt-tokenizer";
  const fs::path dir = seed_cache(cache, info);
  fs::copy_file(real_graph, dir / "model.onnx", fs::copy_options::overwrite_existing);
  std::ofstream(dir / "tokenizer.json") << "definitely not a tokenizer";

  embed::CacheConfig config;
  config.cache_dir = cache.string();
  config.offline = true;
  embed::configure_cache(config);

  embed::Embedder model;
  expect_code(embed::open(embed::ModelId::BgeSmallEnV15, {}, model),
              embed::StatusCode::TokenizerFailed, "a corrupt tokenizer in the cache");
}

// Files a previous run already fetched, if any. Absent them these two cases are
// skipped rather than asserted against a cache that was never populated.
fs::path cached_file(const char* name) {
  const char* dir = std::getenv("CYBORGDB_EMBED_CACHE");
  if (dir == nullptr) return {};
  const embed::ModelInfo& info = embed::info(embed::ModelId::BgeSmallEnV15);
  const fs::path path = fs::path(dir) / "BAAI_bge-small-en-v1.5" /
                        std::string(info.revision) / name;
  return fs::exists(path) ? path : fs::path{};
}

void load_accounting() {
  const embed::LoadStats before = embed::load_stats();
  expect(before.loaded + before.shared > 0, "opens are counted");

  embed::CacheConfig config;
  config.cache_dir = "/nonexistent-for-stats";
  config.offline = true;
  embed::configure_cache(config);
  embed::Embedder model;
  embed::open(embed::ModelId::BgeSmallEnV15, {}, model);

  const embed::LoadStats after = embed::load_stats();
  expect(after.loaded >= before.loaded, "a failed open still counts as an attempt");
  expect(embed::loaded_models().empty(), "nothing is live after a failed open");
}

// Two callers opening one model must load it once. The second waits on the
// first rather than starting its own download.
void concurrent_open(const fs::path& real_graph) {
  if (real_graph.empty()) return;

  embed::CacheConfig config;
  config.cache_dir = std::getenv("CYBORGDB_EMBED_CACHE");
  embed::configure_cache(config);

  const embed::LoadStats before = embed::load_stats();
  std::vector<std::thread> threads;
  std::atomic<int> opened{0};
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&] {
      embed::Embedder model;
      if (embed::open(embed::ModelId::BgeSmallEnV15, {}, model)) {
        opened.fetch_add(1);
        // Hold it so the others find a live session rather than a fresh load.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
  }
  for (auto& thread : threads) thread.join();

  const embed::LoadStats after = embed::load_stats();
  expect(opened.load() == 4, "every concurrent caller gets a session");
  expect(after.loaded - before.loaded <= 1, "concurrent opens load at most once");
  expect(after.shared > before.shared, "the rest share the loaded session");
}

struct Reported {
  embed::DownloadPhase phase;
  std::string name;
  std::string error;
  std::chrono::milliseconds elapsed;
};

// Records what the callback is told for as long as it is in scope.
class Recorder {
 public:
  Recorder() {
    embed::set_download_callback([this](const embed::DownloadEvent& event) {
      std::lock_guard<std::mutex> guard(mutex_);
      events_.push_back({event.phase, std::string(event.name), std::string(event.error), event.elapsed});
    });
  }
  ~Recorder() { embed::set_download_callback({}); }

  std::vector<Reported> take() {
    std::lock_guard<std::mutex> guard(mutex_);
    return std::exchange(events_, {});
  }

 private:
  std::mutex mutex_;
  std::vector<Reported> events_;
};

void expect_download(const std::vector<Reported>& events, embed::DownloadPhase end, const char* what) {
  const std::string name(embed::info(embed::ModelId::BgeSmallEnV15).name);
  expect(events.size() == 2, what);
  if (events.size() != 2) return;
  expect(events[0].phase == embed::DownloadPhase::Started && events[1].phase == end, what);
  expect(events[0].name == name && events[1].name == name, "events name the model");
  expect(events[0].error.empty(), "a start has no error");
  expect(events[1].error.empty() == (end == embed::DownloadPhase::Finished), "only a failure has an error");
  expect(events[1].elapsed >= events[0].elapsed, "the end is no earlier than the start");
}

void download_events_on_failure(const fs::path& scratch) {
  Recorder recorder;
  offline_miss(scratch / "events");
  expect(recorder.take().empty(), "an offline miss reports nothing");
  download_failure(scratch / "events");
  expect_download(recorder.take(), embed::DownloadPhase::Failed, "a failed download is reported");
  digest_mismatch(scratch / "events");
  expect_download(recorder.take(), embed::DownloadPhase::Failed, "a digest mismatch is reported");
}

// Runs with a callback that throws, and with none.
void download_callback_is_optional(const fs::path& scratch) {
  embed::set_download_callback([](const embed::DownloadEvent&) { throw std::runtime_error("callback"); });
  download_failure(scratch / "throwing");
  embed::set_download_callback({});
  download_failure(scratch / "cleared");
}

// Replacing a callback destroys what it captured, which may itself use the API.
void download_callback_may_reenter_on_destruction() {
  struct ClearsOnDestruction {
    ~ClearsOnDestruction() { embed::set_download_callback({}); }
  };
  embed::set_download_callback(
      [held = std::make_shared<ClearsOnDestruction>()](const embed::DownloadEvent&) {});
  embed::set_download_callback({});
  expect(true, "replacing a callback does not hold a lock while destroying the old one");
}

// Serves the real files, which are the only ones that pass verification.
void download_events_on_success(const fs::path& scratch, const fs::path& real_graph,
                                const fs::path& real_tokenizer) {
  if (real_graph.empty() || real_tokenizer.empty()) return;
  const embed::ModelInfo& info = embed::info(embed::ModelId::BgeSmallEnV15);
  embed::CacheConfig config;
  config.cache_dir = (scratch / "events-cache").string();
  config.endpoint = fake_endpoint(scratch / "events-served", info, "");
  const fs::path served = scratch / "events-served" / std::string(info.name) / "resolve" /
                          std::string(info.revision);
  fs::copy_file(real_graph, served / "onnx" / "model.onnx", fs::copy_options::overwrite_existing);
  fs::copy_file(real_tokenizer, served / "tokenizer.json");
  embed::configure_cache(config);

  Recorder recorder;
  std::vector<std::thread> threads;
  std::atomic<int> opened{0};
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&] {
      embed::Embedder model;
      if (embed::open(embed::ModelId::BgeSmallEnV15, {}, model)) opened.fetch_add(1);
    });
  }
  for (auto& thread : threads) thread.join();
  expect(opened.load() == 4, "every concurrent caller gets the downloaded model");
  expect_download(recorder.take(), embed::DownloadPhase::Finished,
                  "two missing files and concurrent opens are one download");

  embed::Embedder model;
  expect(embed::open(embed::ModelId::BgeSmallEnV15, {}, model).ok(), "the cached model opens");
  expect(recorder.take().empty(), "a cached model reports nothing");
  model = {};

  fs::remove(seed_cache(config.cache_dir, info) / "tokenizer.json");
  expect(embed::open(embed::ModelId::BgeSmallEnV15, {}, model).ok(), "a missing tokenizer is fetched");
  expect_download(recorder.take(), embed::DownloadPhase::Finished, "one missing file is a download");
}

}  // namespace

int main() {
  const fs::path scratch = fs::temp_directory_path() / "cyborgdb-embed-error-test";
  fs::remove_all(scratch);
  fs::create_directories(scratch);

  registry_lookups();
  name_lookups();
  status_helpers();
  capabilities();
  unopened_embedder();
  invalid_options();
  unknown_model();
  handle_assignment();
  default_cache_location();
  offline_miss(scratch);
  download_failure(scratch);
  digest_mismatch(scratch);
  foreign_partial(scratch);
  corrupt_graph(scratch, cached_file("tokenizer.json"));
  corrupt_tokenizer(scratch, cached_file("model.onnx"));
  load_accounting();
  concurrent_open(cached_file("model.onnx"));
  download_failure_hides_credentials(scratch);
  download_events_on_failure(scratch);
  download_callback_is_optional(scratch);
  download_callback_may_reenter_on_destruction();
  download_events_on_success(scratch, cached_file("model.onnx"), cached_file("tokenizer.json"));

  fs::remove_all(scratch);
  std::printf("%d checks, %d failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
