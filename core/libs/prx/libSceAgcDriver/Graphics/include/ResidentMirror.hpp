#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_RESIDENTMIRROR_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_RESIDENTMIRROR_HPP

#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

class Buffer;
class ResidentMemory;

using GuestRuns = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

GuestRuns GuestNonzeroBlocks(const GuestRuns& candidates);
bool GuestBytesZero(std::uint64_t begin, std::uint64_t end);
void SetResidentAddressSpaceLimit(std::uint64_t bytes);
void SetHeapMirrorBudget(std::uint64_t bytes);
std::shared_ptr<void> HoldHeapMirror(std::uint64_t address);

namespace Detail {

template<typename WaitIdle>
VkResult CompleteResidentBindWait(VkResult waited, WaitIdle&& waitIdle) {
    if (waited == VK_SUCCESS || waited == VK_ERROR_DEVICE_LOST) return waited;
    return waitIdle();
}

}

class ResidentBuffer : public std::enable_shared_from_this<ResidentBuffer> {
public:
    static constexpr std::uint64_t BlockBytes = 65536;

    class ZeroBatch {
    public:
        void Clear() { spares.clear(); }
        std::size_t ReadyCount() const { return spares.size(); }
    private:
        friend class ResidentBuffer;
        VkDevice device = VK_NULL_HANDLE;
        std::uint64_t size = 0;
        std::vector<std::shared_ptr<ResidentBuffer>> spares;
    };

    static std::shared_ptr<ResidentBuffer> Create(const Context& context, std::uint64_t base, std::uint64_t bytes, const GuestRuns& backed);
    static std::shared_ptr<ResidentBuffer> Create(const Context& context, std::uint64_t base, std::uint64_t bytes, const GuestRuns& backed, ZeroBatch* batch);
    struct CreationRequest {
        std::uint64_t base = 0;
        std::uint64_t bytes = 0;
        GuestRuns backed;
    };
    static std::vector<std::shared_ptr<ResidentBuffer>> CreateBatch(const Context& context, std::span<const CreationRequest> requests);
    ~ResidentBuffer();
    ResidentBuffer(const ResidentBuffer&) = delete;
    ResidentBuffer& operator=(const ResidentBuffer&) = delete;

    VkBuffer Handle() const { return buffer; }
    VkDeviceAddress DeviceAddress() const { return address + lead; }
    std::uint64_t Origin() const { return origin; }
    std::uint64_t BoundBytes() const { return bound * BlockBytes; }
    std::uint32_t MemoryType() const { return type; }
    std::byte* Block(std::uint64_t guest) const;
    std::uint64_t UnboundBytes(const GuestRuns& runs) const;
    void Bind(const GuestRuns& runs);
    void MarkChanged(std::uint64_t begin, std::uint64_t end);
    void Read(std::uint64_t guest, std::span<std::byte> out) const;
    void Store(std::uint64_t guest, std::span<const std::byte> bytes);
    std::shared_ptr<Buffer> RecordReadback(VkCommandBuffer commands, std::uint64_t guest, std::uint64_t bytes) const;
    void ReadDevice(std::uint64_t guest, std::span<std::byte> out);
    std::uint64_t UploadSerial(std::uint64_t begin, std::uint64_t end) const;
    static void FlushChanged(const Context& context);

private:
    struct Slot {
        void* slab = nullptr;
        std::uint32_t index = 0;
        std::byte* host = nullptr;
    };
    ResidentBuffer(const Context& context, std::uint64_t base, std::uint64_t bytes, const GuestRuns& backed);
    ResidentBuffer(const Context& context, std::uint64_t base, std::uint64_t bytes, const GuestRuns& backed, std::vector<VkSparseMemoryBind>* deferred);
    ResidentBuffer(const Context& context, std::uint64_t base, std::uint64_t bytes, const GuestRuns& backed, std::vector<VkSparseMemoryBind>* deferred, bool reserveHere);
    static void submitBatch(const Context& context, std::span<const VkSparseBufferMemoryBindInfo> binds);
    void resolveAddress();
    std::size_t blockIndex(std::uint64_t guest) const;
    void submit(const std::vector<VkSparseMemoryBind>& binds);
    void flush();
    std::shared_ptr<Buffer> readbackBatch(std::uint64_t guest, std::uint64_t bytes);
    void release() noexcept;

    Context context;
    std::shared_ptr<ResidentMemory> memory;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    std::uint32_t type = 0;
    std::uint64_t origin = 0;
    std::uint64_t lead = 0;
    std::uint64_t size = 0;
    std::uint64_t bound = 0;
    std::vector<Slot> slots;
    std::vector<std::uint64_t> uploads;
    std::uint64_t uploadCounter = 0;
    std::mutex changedMutex;
    GuestRuns changed;
};

}

#endif
