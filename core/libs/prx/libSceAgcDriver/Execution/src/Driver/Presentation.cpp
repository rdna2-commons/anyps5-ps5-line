#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Queues/WorkerAffinity.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/NanSpeculationCounters.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTimer.hpp"
#include <algorithm>
#include "prx/libSceAgcDriver/Execution/include/TracyZone.hpp"
#include <cstdlib>
#include "prx/libc/include/HostThread.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include <atomic>
#include <limits>
#include <chrono>
#include <cstdio>
#include <thread>

namespace AgcDriver::DriverDetail {

namespace {
std::atomic<bool> catchUpPresented{false};
}

std::uint32_t Driver::ReserveEopFlip(const FlipInfo& info) {
    std::lock_guard lock(mutex);
    require(nextEopToken <= EopFlipTokenLimit, "EOP flip token space exhausted");
    return reserveEopFlip(info, nextEopToken);
}

std::uint32_t Driver::ReserveEopFlipAt(const FlipInfo& info, std::uint32_t token) {
    std::lock_guard lock(mutex);
    return reserveEopFlip(info, token);
}

std::uint32_t Driver::reserveEopFlip(const FlipInfo& info, std::uint32_t token) {
    rethrowFailure();
    checkStopping();
    require(token >= EopFlipTokenBase && token <= EopFlipTokenLimit, "EOP flip token is out of range");
    const auto output = outputs.find(info.handle);
    require(output != outputs.end(), "EOP flip references an unregistered video output");
    if (const auto found = eopFlips.find(token); found != eopFlips.end()) {
        const auto& reserved = found->second.info;
        require(reserved.handle == info.handle && reserved.index == info.index && reserved.mode == info.mode && reserved.argument == info.argument, "EOP flip token is reserved for a different flip");
        throw EopFlipAlreadyReserved{};
    }
    auto request = output->second->TryReserve(info);
    if (!request) return 0;
    eopFlips.emplace(token, EopFlip{info, std::move(request)});
    nextEopToken = std::max(nextEopToken, token + 1);
    return token;
}

std::vector<std::uint32_t> Driver::PendingEopFlipTokens() {
    std::lock_guard lock(mutex);
    std::vector<std::uint32_t> tokens;
    for (const auto& [token, flip] : eopFlips) tokens.push_back(token);
    return tokens;
}

void Driver::RegisterVideoOutput(std::uint32_t handle, const std::shared_ptr<IVideoOutput>& output) {
    require(output != nullptr, "null video output");
    std::lock_guard lock(mutex);
    rethrowFailure();
    checkStopping();
    require(outputs.emplace(handle, output).second, "video output already registered");
}

void Driver::UnregisterVideoOutput(std::uint32_t handle, const std::shared_ptr<IVideoOutput>& output) {
    std::lock_guard lock(mutex);
    const auto it = outputs.find(handle);
    require(it != outputs.end() && it->second == output, "video output registration mismatch");
    std::erase_if(eopFlips, [handle](const auto& entry) { return entry.second.info.handle == handle; });
    outputs.erase(it);
}

void Driver::AttachWindow(const PresentationWindow& window) {
    CheckFailure();
    std::unique_lock replacing(deviceReplacement);
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Present);
    PerformanceTimer timing("Driver.AttachWindow");
    std::lock_guard lock(GuestMemory::GpuMutex());
    timing.Mark("gpu_mutex_wait");
    if (device) {
        require(device->Window() == nullptr, "a window is already attached to the device");
        device->PrepareForReplacement();
        replacedDevices.push_back(device);
        timing.Mark("device_replacement");
    }
    device = std::make_shared<VulkanDevice>(&window);
    timing.Mark("vulkan_device_create");
    static const bool catchUp = std::getenv("APS5_CATCHUP_IMPORTS") != nullptr;
    if (!catchUp) return;
    std::weak_ptr<VulkanDevice> created = device.Load();
    const auto minBytes = std::getenv("APS5_CATCHUP_MIN_MIB") != nullptr ? std::strtoull(std::getenv("APS5_CATCHUP_MIN_MIB"), nullptr, 10) << 20u : std::uint64_t{16} << 20u;
    std::vector<std::weak_ptr<const GuestAllocations::Range>> mappedBeforeDevice;
    {
        const auto lease = GuestAllocations::GuestAllocationsAcquireRegistered_nid_postfix();
        for (const auto& range : lease) {
            if (range != nullptr && range->gpu && range->bytes >= minBytes) mappedBeforeDevice.push_back(range);
        }
    }
    try {
        Libc::StartHostThread([created, minBytes, pending = std::move(mappedBeforeDevice)] {
            PerformanceTrace::BindThread("catch-up import");
            static const bool afterPresent = std::getenv("APS5_CATCHUP_AT_ATTACH") == nullptr;
            for (int wait = 0; afterPresent && !catchUpPresented.load(std::memory_order_acquire) && wait < 2000; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (const char* delay = std::getenv("APS5_CATCHUP_DELAY_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::strtoull(delay, nullptr, 10)));
            const auto started = std::chrono::steady_clock::now();
            const auto generation = std::numeric_limits<std::uint64_t>::max();
            std::size_t accepted = 0;
            std::size_t declined = 0;
            std::uint64_t acceptedBytes = 0;
            for (const auto& candidate : pending) {
                const auto range = candidate.lock();
                if (range == nullptr) continue;
                const GuestAllocations::Mapped one{range};
                bool done = false;
                for (int attempt = 0; attempt < 8 && !done; ++attempt) {
                    const auto current = created.lock();
                    if (current == nullptr || Driver::Get().device.Load() != current) return;
                    try {
                        done = current->ImportGuestMemory(one, generation, false);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "[catchup] import failed: %s\n", error.what());
                        return;
                    }
                    if (!done) std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                if (done) {
                    ++accepted;
                    acceptedBytes += range->bytes;
                } else {
                    ++declined;
                }
            }
            std::fprintf(stderr, "[catchup] %zu ranges (%.1f MiB) accepted, %zu declined, %.3f s\n", accepted, acceptedBytes / 1048576.0, declined, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
            const auto chunk = std::getenv("APS5_CATCHUP_CHUNK_MIB") != nullptr ? std::strtoull(std::getenv("APS5_CATCHUP_CHUNK_MIB"), nullptr, 10) << 20u : std::uint64_t{8} << 20u;
            if (chunk == 0) return;
            const auto pooled = std::chrono::steady_clock::now();
            const auto poolSeconds = std::getenv("APS5_CATCHUP_POOL_SECONDS") != nullptr ? std::strtod(std::getenv("APS5_CATCHUP_POOL_SECONDS"), nullptr) : 8.0;
            std::size_t passes = 0;
            std::size_t chunks = 0;
            std::size_t refused = 0;
            std::uint64_t lastPooled = 0;
            int unchanged = 0;
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - pooled).count() < poolSeconds) {
                std::vector<std::weak_ptr<const GuestAllocations::Range>> heads;
                std::uint64_t pooledBytes = 0;
                {
                    static const std::uint64_t minRun = (std::getenv("APS5_CATCHUP_POOL_MIN_RUN_MIB") != nullptr ? std::strtoull(std::getenv("APS5_CATCHUP_POOL_MIN_RUN_MIB"), nullptr, 10) : 256ull) << 20u;
                    const auto lease = GuestAllocations::GuestAllocationsAcquireRegistered_nid_postfix();
                    std::vector<std::shared_ptr<const GuestAllocations::Range>> run;
                    std::uint64_t runBytes = 0;
                    const auto flush = [&] {
                        if (runBytes >= minRun) {
                            std::uint64_t covered = 0;
                            for (const auto& range : run) {
                                pooledBytes += range->bytes;
                                if (range->address < covered) continue;
                                heads.push_back(range);
                                covered = range->address + chunk;
                            }
                        }
                        run.clear();
                        runBytes = 0;
                    };
                    for (const auto& range : lease) {
                        if (range == nullptr || !range->gpu || range->bytes >= minBytes) {
                            flush();
                            continue;
                        }
                        if (!run.empty() && run.back()->address + run.back()->bytes != range->address) flush();
                        run.push_back(range);
                        runBytes += range->bytes;
                    }
                    flush();
                }
                ++passes;
                static const int stablePasses = std::getenv("APS5_CATCHUP_POOL_STABLE") != nullptr ? std::atoi(std::getenv("APS5_CATCHUP_POOL_STABLE")) : 4;
                if (pooledBytes != lastPooled) {
                    lastPooled = pooledBytes;
                    unchanged = 0;
                    if (stablePasses != 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        continue;
                    }
                } else if (stablePasses == 0 || ++unchanged != stablePasses) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
                {
                    const auto passStart = std::chrono::steady_clock::now();
                    for (const auto& candidate : heads) {
                        const auto range = candidate.lock();
                        if (range == nullptr) continue;
                        const auto current = created.lock();
                        if (current == nullptr || Driver::Get().device.Load() != current) return;
                        try {
                            if (current->CatchUpGuestMemory(GuestAllocations::Mapped{range}, chunk)) ++chunks;
                            else ++refused;
                        } catch (const std::exception& error) {
                            std::fprintf(stderr, "[catchup] pool import failed: %s\n", error.what());
                            return;
                        }
                    }
                    std::fprintf(stderr, "[catchup] pool pass at +%.3f s: %zu heads over %.1f MiB of small ranges, %.3f s\n", std::chrono::duration<double>(passStart - pooled).count(), heads.size(), pooledBytes / 1048576.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - passStart).count());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            std::fprintf(stderr, "[catchup] pool: %zu passes, %zu heads passed, %zu refused\n", passes, chunks, refused);
        }).detach();
    } catch (const std::system_error&) {
    }
}

void Driver::TracePresent(std::uint32_t width, std::uint32_t height) {
    if (PerformanceTrace::Configured()) PerformanceTrace::Present(width, height, device.Load().get());
}

void Driver::Present(const PresentationWindow& window, const DisplayBuffer* buffer, const DisplayBuffer* plane, bool opaque, void (*gpuReady)(void*), void* context) {
    if (PerformanceTrace::Configured()) PerformanceTrace::Present(window.width, window.height, device.Load().get());
    PerformanceContext timingContext(window.timing.get());
    PerformanceTimer timing("Driver.Present");
    catchUpPresented.store(true, std::memory_order_release);
    static thread_local bool pinned = false;
    if (!pinned) {
        pinned = true;
        PinWorkerThread("presenter");
        NameDriverThread("presenter");
        GuestMemory::MarkPresenterThread();
    }
    CheckFailure();
    require(gpuReady != nullptr && context != nullptr, "missing GPU completion callback");
    require(window.getDrawableSize != nullptr, "missing window drawable size query");

    static const bool syncFlip = std::getenv("APS5_SYNC_FLIP") != nullptr;
    static const std::size_t inFlight = VulkanDevice::FlipInFlight();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    std::shared_ptr<VulkanDevice> presenting;
    timing.Mark("validate");
    try {
        bool submitted = false;
        bool presentable = false;
        bool trailing = false;
        bool queueUnlocked = false;
        double waitedMs = 0;
        {
            GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Present);
            std::lock_guard lock(GuestMemory::GpuMutex());
            timing.Mark("gpu_mutex_wait");
            require(device != nullptr && device->Window() == window.context, "presentation window is not attached to the device");
            presenting = device;
            timing.Mark("device_setup");
            std::uint32_t drawableWidth = 0;
            std::uint32_t drawableHeight = 0;
            window.getDrawableSize(window.context, &drawableWidth, &drawableHeight);
            presenting->Resize(drawableWidth, drawableHeight);
            presenting->SelectDynamicRange(buffer);
            timing.Mark("resize");
            presentable = presenting->Presentable();
            if (buffer != nullptr) require(buffer->width == window.width && buffer->height == window.height, "display buffer extent differs from output");
        }

        if (presentable && !syncFlip) {
            if (inFlight != 0) {

                waitedMs = presenting->RetirePresents(presenting->PresentWaitsForSlots(buffer) ? 0 : inFlight);
                timing.Mark("inflight_wait");
            }
            presentable = presenting->AcquireImage();
            timing.Mark("acquire_image");
        }
        if (presentable) {
            GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Present);
            std::lock_guard lock(GuestMemory::GpuMutex());
            timing.Mark("gpu_mutex_wait");
            if (buffer != nullptr) {
                if (syncFlip) {
                    presenting->WaitIdle();
                    timing.Mark("device_idle_wait");
                }
                submitted = presenting->PresentDisplayBuffer(*buffer, plane);
                timing.Mark("present_display_buffer");
            } else {
                submitted = presenting->PresentClear(window.width, window.height, opaque, plane);
                timing.Mark("present_clear");
            }
            if (submitted && syncFlip) {
                waitedMs = presenting->FinishPresent();
                timing.Mark("render_fence_wait");
            }
            if (submitted && (syncFlip || inFlight != 0)) {

                if (presenting->PresentsOnOwnQueue()) {
                    queueUnlocked = true;
                } else {
                    presenting->QueuePresent();
                    timing.Mark("queue_present");
                }
                trailing = !syncFlip;
                submitted = false;
            }
        }
        if (queueUnlocked) {
            presenting->QueuePresent();
            timing.Mark("queue_present");
        }
        if (trailing) {
            waitedMs += presenting->FinishPresent();
            timing.Mark("render_fence_wait");
        }
        if (submitted) {
            waitedMs = presenting->FinishPresent();
            timing.Mark("render_fence_wait");

            if (presenting->PresentsOnOwnQueue()) {
                presenting->QueuePresent();
            } else {
                GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Present);
                std::lock_guard lock(GuestMemory::GpuMutex());
                presenting->QueuePresent();
            }
            timing.Mark("queue_present");
        }
        gpuReady(context);
        timing.Mark("release_and_callback");
        TracyZone::MarkFrame();
        if (profile) reportPresents(waitedMs, inFlight);
        CheckFailure();
    } catch (const ProcessShutdown&) {
        throw;
    } catch (...) {
        ReportFailure(std::current_exception());
        throw;
    }
}

void Driver::reportPresents(double waitedMs, std::size_t inFlight) {
    static std::vector<double> waits;
    static VulkanDevice::PresentStatistics previous{};
    static std::uint64_t previousFlips = 0, windowSerial = 0, previousUnsignaled = 0;
    static auto lastReport = std::chrono::steady_clock::now();
    waits.push_back(waitedMs);
    if (waits.size() == 1) windowSerial = flipSerial.load();
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    ReportNanSpeculationCounters("boot");
    std::sort(waits.begin(), waits.end());
    const auto percentile = [&](double fraction) { return waits.empty() ? 0.0 : waits[std::min(waits.size() - 1, static_cast<std::size_t>(fraction * static_cast<double>(waits.size())))]; };
    const auto counts = VulkanDevice::PresentCounts();
    const auto presents = counts.presents - previous.presents;
    const double perPresent = presents != 0 ? 1.0 / static_cast<double>(presents) : 0.0;
    const auto dropped = counts.acquireDrops - previous.acquireDrops;
    const double perFrame = presents + dropped != 0 ? 1.0 / static_cast<double>(presents + dropped) : 0.0;
    const auto flips = flipsCounted.load() - previousFlips;
    const double perFlip = flips != 0 ? 1.0 / static_cast<double>(flips) : 0.0;
    const auto serial = flipSerial.load();
    AgcDriver::ProfilePrint_nid_no_patch( "[present] %llu presents over 10 s (%llu dropped: no free swapchain image; %zu may trail on the GPU); %s p50 %.2f ms, p90 %.2f ms, max %.2f ms over %zu; per frame, presented or dropped: GPU busy %.1f ms, idle gaps %.1f ms (%llu batches without a completion record); per flip: %.1f batches recorded (%.1f unsignaled at the flip); per present: %.1f batches ahead of the blit, %.1f after it; after the flip packet: last submit %.1f ms, blit submit %.1f ms; in-place reads overwritten before execution: %llu of %llu checked; waits for the display keys' writer outside the GPU mutex: %llu, %.1f ms\n", static_cast<unsigned long long>(presents), static_cast<unsigned long long>(dropped), inFlight, inFlight != 0 ? "inflight_wait" : "render_fence_wait", percentile(0.5), percentile(0.9), waits.empty() ? 0.0 : waits.back(), waits.size(), (counts.gpuBusyMs - previous.gpuBusyMs) * perFrame, (counts.gpuGapMs - previous.gpuGapMs) * perFrame, static_cast<unsigned long long>(counts.gpuUnread - previous.gpuUnread), static_cast<double>(serial - windowSerial) * perFlip, static_cast<double>(flipBatchesUnsignaled.load() - previousUnsignaled) * perFlip, static_cast<double>(counts.batchesAheadOfBlit - previous.batchesAheadOfBlit) * perPresent, static_cast<double>(counts.batchesAfterFlip - previous.batchesAfterFlip) * perPresent, (counts.lastSubmitAfterFlipMs - previous.lastSubmitAfterFlipMs) * perPresent, (counts.blitSubmitAfterFlipMs - previous.blitSubmitAfterFlipMs) * perPresent, static_cast<unsigned long long>(counts.readsOverwritten - previous.readsOverwritten), static_cast<unsigned long long>(counts.readsChecked - previous.readsChecked), static_cast<unsigned long long>(counts.keyWriterWaits - previous.keyWriterWaits), counts.keyWriterWaitMs - previous.keyWriterWaitMs);
    previous = counts;
    previousFlips = flipsCounted.load();
    previousUnsignaled = flipBatchesUnsignaled.load();
    waits.clear();
}

void Driver::ReleaseWindow(void* window) {
    std::lock_guard lock(GuestMemory::GpuMutex());
    if (device && device->Window() == window) device.Reset();
}

}
