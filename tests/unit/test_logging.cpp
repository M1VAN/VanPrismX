#include "core/logging.h"

#include <gtest/gtest.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

struct CapturedMessage {
    vpx::core::LogLevel level = vpx::core::LogLevel::Info;
    vpx::core::LogCategory category = vpx::core::LogCategory::Core;
    std::string text;
};

class CaptureSink final : public vpx::core::ILogSink {
public:
    explicit CaptureSink(std::vector<CapturedMessage>& out, std::mutex& mtx)
        : m_out(out)
        , m_mutex(mtx) {}

    void OnLog(const vpx::core::LogEvent& event) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_out.push_back(CapturedMessage{
            .level = event.level,
            .category = event.category,
            .text = std::string(event.message)
        });
    }

    void Flush() override {}

private:
    std::vector<CapturedMessage>& m_out;
    std::mutex& m_mutex;
};

class LoggingTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Always shut down before InitLogging() to avoid overwriting a joinable worker thread
        vpx::core::ShutdownLogging();
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        const char* testName = (info != nullptr && info->name() != nullptr) ? info->name() : "logging";
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        std::random_device rd;
        m_tempLogPath = std::filesystem::temp_directory_path() /
            std::format("vpx_unit_test_{}_{}_{:08x}.log", testName, tick, rd());
        vpx::core::InitLogging(m_tempLogPath.string());
        // Owned by fixture so TearDown()'s ShutdownLogging() joins the worker before destruction
        vpx::core::RegisterSink(std::make_unique<CaptureSink>(m_captured, m_captureMutex));
    }

    void TearDown() override {
        vpx::core::ShutdownLogging();
        std::error_code ec;
        std::filesystem::remove(m_tempLogPath, ec);
    }

    std::filesystem::path m_tempLogPath;
    std::vector<CapturedMessage> m_captured;
    std::mutex m_captureMutex;
};

TEST_F(LoggingTest, MultiThreadedBurstDeliversAllMessagesUntorn) {
    // Bounded strictly below k_LogRingBufferCapacity (1024) so producers never lap unread slots
    constexpr uint32_t k_ThreadCount = 8u;
    constexpr uint32_t k_MsgsPerThread = 64u;
    static_assert(k_ThreadCount * k_MsgsPerThread < vpx::core::k_LogRingBufferCapacity);

    std::vector<std::thread> threads;
    threads.reserve(k_ThreadCount);
    for (uint32_t tid = 0; tid < k_ThreadCount; ++tid) {
        threads.emplace_back([tid]() {
            for (uint32_t seq = 0; seq < k_MsgsPerThread; ++seq) {
                VPX_LOG_INFO(Core, "tid={} seq={}", tid, seq);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }

    vpx::core::FlushLogging();

    std::lock_guard<std::mutex> lock(m_captureMutex);
    EXPECT_EQ(m_captured.size(), static_cast<size_t>(k_ThreadCount) * k_MsgsPerThread);
    std::array<std::array<uint8_t, k_MsgsPerThread>, k_ThreadCount> seen{};
    for (const auto& msg : m_captured) {
        ASSERT_TRUE(msg.text.starts_with("tid=")) << "Torn log message: '" << msg.text << "'";
        const size_t seqPos = msg.text.find(" seq=");
        ASSERT_NE(seqPos, std::string::npos) << "Torn log message: '" << msg.text << "'";
        EXPECT_EQ(msg.text.find('\0'), std::string::npos);

        uint32_t tid = 0;
        uint32_t seq = 0;
        const char* tidBegin = msg.text.data() + 4;
        const char* tidEnd = msg.text.data() + seqPos;
        const char* seqBegin = msg.text.data() + seqPos + 5;
        const char* seqEnd = msg.text.data() + msg.text.size();
        const auto [p1, e1] = std::from_chars(tidBegin, tidEnd, tid);
        const auto [p2, e2] = std::from_chars(seqBegin, seqEnd, seq);
        ASSERT_EQ(e1, std::errc{}) << "Malformed tid in '" << msg.text << "'";
        ASSERT_EQ(p1, tidEnd);
        ASSERT_EQ(e2, std::errc{}) << "Malformed seq in '" << msg.text << "'";
        ASSERT_EQ(p2, seqEnd);
        ASSERT_LT(tid, k_ThreadCount);
        ASSERT_LT(seq, k_MsgsPerThread);
        EXPECT_EQ(seen[tid][seq], 0u) << "Duplicate log message tid=" << tid << " seq=" << seq;
        seen[tid][seq] = 1u;
    }
    for (uint32_t tid = 0; tid < k_ThreadCount; ++tid) {
        for (uint32_t seq = 0; seq < k_MsgsPerThread; ++seq) {
            EXPECT_EQ(seen[tid][seq], 1u) << "Missing log message tid=" << tid << " seq=" << seq;
        }
    }
}

TEST_F(LoggingTest, LongMessageIsSafelyTruncatedWithoutOverflow) {
    const std::string huge(1024u, 'X');
    VPX_LOG_INFO(Core, "{}", huge);
    vpx::core::FlushLogging();

    std::lock_guard<std::mutex> lock(m_captureMutex);
    ASSERT_EQ(m_captured.size(), 1u);
    EXPECT_EQ(m_captured[0].text.size(), vpx::core::k_MaxLogMessageSize - 1u);
    EXPECT_EQ(m_captured[0].text, std::string(vpx::core::k_MaxLogMessageSize - 1u, 'X'));
}

} // namespace
