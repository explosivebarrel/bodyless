// Minimal, clean OpenVR GenericTracker driver for BodyLess.
// Listens on UDP 127.0.0.1:39571 for 36-byte TrackerPacket messages
// and exposes 8 GenericTrackers (BODYLESS_0..7) without touching HMD or
// hand controller bindings.

#include <winsock2.h>
#include <ws2tcpip.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "openvr_driver.h"

namespace {

constexpr uint16_t kListenPort = 39571;
constexpr uint32_t kPacketMagic = 0x424C5452;  // "BLTR"
constexpr size_t kNumTrackers = 8;

#pragma pack(push, 1)
struct TrackerPacket {
    uint32_t magic;
    uint8_t slot;
    uint8_t active;
    uint16_t reserved;
    float px, py, pz;
    float qx, qy, qz, qw;
};
#pragma pack(pop)
static_assert(sizeof(TrackerPacket) == 36, "TrackerPacket must be 36 bytes");

constexpr const char* kRoleTypes[kNumTrackers] = {
    "vive_tracker_waist",
    "vive_tracker_chest",
    "vive_tracker_right_foot",
    "vive_tracker_left_foot",
    "vive_tracker_right_knee",
    "vive_tracker_left_knee",
    "vive_tracker_right_elbow",
    "vive_tracker_left_elbow",
};

class BodyLessTracker final : public vr::ITrackedDeviceServerDriver {
public:
    explicit BodyLessTracker(uint8_t slot)
        : slot_(slot),
          serial_("BODYLESS_" + std::to_string(slot)),
          role_type_(slot < kNumTrackers ? kRoleTypes[slot] : "vive_tracker") {
        std::memset(&pose_, 0, sizeof(pose_));
        pose_.poseIsValid = false;
        pose_.result = vr::TrackingResult_Uninitialized;
        pose_.deviceIsConnected = false;
        pose_.willDriftInYaw = false;
        pose_.shouldApplyHeadModel = false;
        pose_.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
        pose_.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};
        pose_.qRotation = {1.0, 0.0, 0.0, 0.0};
    }

    const std::string& Serial() const { return serial_; }

    vr::EVRInitError Activate(uint32_t unObjectId) override {
        object_id_ = unObjectId;
        auto props = vr::VRProperties()->TrackedDeviceToPropertyContainer(unObjectId);
        vr::VRProperties()->SetStringProperty(props, vr::Prop_SerialNumber_String, serial_.c_str());
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ModelNumber_String, "BodyLess Tracker");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ManufacturerName_String, "BodyLess");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_TrackingSystemName_String, "bodyless");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_RenderModelName_String, "{htc}vr_tracker_vive_1_0");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ControllerType_String, role_type_.c_str());
        vr::VRProperties()->SetStringProperty(props, vr::Prop_InputProfilePath_String, "{htc}/input/vive_tracker_profile.json");
        vr::VRProperties()->SetInt32Property(props, vr::Prop_ControllerRoleHint_Int32, vr::TrackedControllerRole_OptOut);
        vr::VRProperties()->SetInt32Property(props, vr::Prop_DeviceClass_Int32, vr::TrackedDeviceClass_GenericTracker);
        vr::VRProperties()->SetBoolProperty(props, vr::Prop_WillDriftInYaw_Bool, false);
        vr::VRProperties()->SetBoolProperty(props, vr::Prop_DeviceIsWireless_Bool, true);
        vr::VRProperties()->SetBoolProperty(props, vr::Prop_DeviceProvidesBatteryStatus_Bool, false);
        vr::VRProperties()->SetBoolProperty(props, vr::Prop_Identifiable_Bool, false);
        return vr::VRInitError_None;
    }

    void Deactivate() override {
        object_id_ = vr::k_unTrackedDeviceIndexInvalid;
    }

    void EnterStandby() override {}

    void* GetComponent(const char* /*pchComponentNameAndVersion*/) override {
        return nullptr;
    }

    void DebugRequest(const char* /*pchRequest*/, char* pchResponseBuffer, uint32_t unResponseBufferSize) override {
        if (unResponseBufferSize > 0) {
            pchResponseBuffer[0] = '\0';
        }
    }

    vr::DriverPose_t GetPose() override {
        std::lock_guard<std::mutex> lock(mu_);
        return pose_;
    }

    void UpdateFromPacket(const TrackerPacket& pkt, std::chrono::steady_clock::time_point now) {
        if (object_id_ == vr::k_unTrackedDeviceIndexInvalid) {
            return;
        }
        vr::DriverPose_t p;
        {
            std::lock_guard<std::mutex> lock(mu_);
            const bool is_active = (pkt.active != 0);
            pose_.deviceIsConnected = is_active;
            pose_.poseIsValid = is_active;
            pose_.result = is_active ? vr::TrackingResult_Running_OK : vr::TrackingResult_Uninitialized;
            if (is_active) {
                // Unity LH (+X right, +Y up, +Z forward) -> OpenVR RH (+X right, +Y up, -Z forward)
                pose_.vecPosition[0] = static_cast<double>(pkt.px);
                pose_.vecPosition[1] = static_cast<double>(pkt.py);
                pose_.vecPosition[2] = static_cast<double>(-pkt.pz);
                pose_.qRotation.w = static_cast<double>(pkt.qw);
                pose_.qRotation.x = static_cast<double>(-pkt.qx);
                pose_.qRotation.y = static_cast<double>(-pkt.qy);
                pose_.qRotation.z = static_cast<double>(pkt.qz);
            }
            last_update_ = now;
            has_ever_updated_ = is_active;
            p = pose_;
        }
        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(object_id_, p, sizeof(vr::DriverPose_t));
    }

    void CheckTimeout(std::chrono::steady_clock::time_point now) {
        if (object_id_ == vr::k_unTrackedDeviceIndexInvalid) {
            return;
        }
        vr::DriverPose_t p;
        bool should_emit = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (has_ever_updated_ && pose_.deviceIsConnected) {
                auto age = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_update_).count();
                if (age > 2000) {
                    pose_.deviceIsConnected = false;
                    pose_.poseIsValid = false;
                    pose_.result = vr::TrackingResult_Uninitialized;
                    p = pose_;
                    should_emit = true;
                }
            }
        }
        if (should_emit) {
            vr::VRServerDriverHost()->TrackedDevicePoseUpdated(object_id_, p, sizeof(vr::DriverPose_t));
        }
    }

private:
    uint8_t slot_;
    std::string serial_;
    std::string role_type_;
    uint32_t object_id_ = vr::k_unTrackedDeviceIndexInvalid;
    std::mutex mu_;
    vr::DriverPose_t pose_{};
    std::chrono::steady_clock::time_point last_update_{};
    bool has_ever_updated_ = false;
};

class BodyLessProvider final : public vr::IServerTrackedDeviceProvider {
public:
    vr::EVRInitError Init(vr::IVRDriverContext* pDriverContext) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(pDriverContext);

        for (uint8_t i = 0; i < kNumTrackers; ++i) {
            auto tr = std::make_unique<BodyLessTracker>(i);
            vr::VRServerDriverHost()->TrackedDeviceAdded(
                tr->Serial().c_str(),
                vr::TrackedDeviceClass_GenericTracker,
                tr.get()
            );
            trackers_.push_back(std::move(tr));
        }

        stop_flag_.store(false);
        rx_thread_ = std::thread(&BodyLessProvider::RxLoop, this);
        return vr::VRInitError_None;
    }

    void Cleanup() override {
        stop_flag_.store(true);
        if (sock_ != INVALID_SOCKET) {
            closesocket(sock_);
            sock_ = INVALID_SOCKET;
        }
        if (rx_thread_.joinable()) {
            rx_thread_.join();
        }
        trackers_.clear();
        if (wsa_started_) {
            WSACleanup();
            wsa_started_ = false;
        }
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }

    const char* const* GetInterfaceVersions() override {
        return vr::k_InterfaceVersions;
    }

    void RunFrame() override {}

    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}

private:
    void RxLoop() {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            return;
        }
        wsa_started_ = true;

        sock_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (sock_ == INVALID_SOCKET) {
            return;
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(kListenPort);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (bind(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
            closesocket(sock_);
            sock_ = INVALID_SOCKET;
            return;
        }

        DWORD timeout_ms = 200;
        setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));

        char buf[1024];
        auto last_wd = std::chrono::steady_clock::now();

        while (!stop_flag_.load()) {
            int n = recv(sock_, buf, sizeof(buf), 0);
            auto now = std::chrono::steady_clock::now();
            if (n >= static_cast<int>(sizeof(TrackerPacket))) {
                const int count = n / static_cast<int>(sizeof(TrackerPacket));
                for (int i = 0; i < count; ++i) {
                    TrackerPacket pkt{};
                    std::memcpy(&pkt, buf + i * sizeof(TrackerPacket), sizeof(TrackerPacket));
                    if (pkt.magic == kPacketMagic && pkt.slot < trackers_.size()) {
                        trackers_[pkt.slot]->UpdateFromPacket(pkt, now);
                    }
                }
            }
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_wd).count() >= 500) {
                last_wd = now;
                for (auto& tr : trackers_) {
                    tr->CheckTimeout(now);
                }
            }
        }
    }

    std::vector<std::unique_ptr<BodyLessTracker>> trackers_;
    std::atomic<bool> stop_flag_{false};
    std::thread rx_thread_;
    SOCKET sock_ = INVALID_SOCKET;
    bool wsa_started_ = false;
};

BodyLessProvider g_provider;

}  // namespace

extern "C" __declspec(dllexport) void* HmdDriverFactory(const char* pInterfaceName, int* pReturnCode) {
    if (std::strcmp(pInterfaceName, vr::IServerTrackedDeviceProvider_Version) == 0) {
        return &g_provider;
    }
    if (pReturnCode) {
        *pReturnCode = vr::VRInitError_Init_InterfaceNotFound;
    }
    return nullptr;
}
