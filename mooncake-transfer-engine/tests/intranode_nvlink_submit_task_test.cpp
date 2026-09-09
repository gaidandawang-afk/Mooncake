// Copyright 2026 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/serialization.h"
#include "cuda_alike.h"
#include "transfer_metadata.h"
#include "transport/intranode_nvlink_transport/intranode_nvlink_transport.h"

using namespace mooncake;

namespace {

class TestableIntraNodeNvlinkTransport : public IntraNodeNvlinkTransport {
   public:
    int bind(std::string server_name,
             const std::shared_ptr<TransferMetadata> &metadata) {
        return install(server_name, metadata, nullptr);
    }
};

TEST(IntraNodeNvlinkSubmitTaskTest, PeerSetupFailureOnlyFailsMatchingTask) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device required";
    }

    constexpr Transport::SegmentID kRemoteSegment = 1;
    constexpr uint64_t kRemoteAddress = 0x20000;
    constexpr size_t kLength = 16;

    void *source = nullptr;
    void *local_target_0 = nullptr;
    void *local_target_2 = nullptr;
    ASSERT_EQ(cudaMalloc(&source, kLength), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&local_target_0, kLength), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&local_target_2, kLength), cudaSuccess);

    auto metadata = std::make_shared<TransferMetadata>(P2PHANDSHAKE);
    TestableIntraNodeNvlinkTransport transport;
    ASSERT_EQ(transport.bind("unit-test-server:1234", metadata), 0);

    auto remote_desc = std::make_shared<TransferMetadata::SegmentDesc>();
    remote_desc->name = "failed-peer:1234";
    remote_desc->protocol = "nvlink_intra";
    TransferMetadata::BufferDesc remote_buffer;
    remote_buffer.addr = kRemoteAddress;
    remote_buffer.length = kLength;
    // An all-zero handle deterministically exercises cudaIpcOpenMemHandle's
    // invalid-resource path, matching a dead peer's stale IPC metadata.
    cudaIpcMemHandle_t invalid_handle{};
    remote_buffer.shm_name =
        serializeBinaryData(&invalid_handle, sizeof(invalid_handle));
    remote_desc->buffers.push_back(std::move(remote_buffer));
    ASSERT_EQ(metadata->addLocalSegment(kRemoteSegment, remote_desc->name,
                                        std::move(remote_desc)),
              0);

    std::vector<Transport::TransferRequest> requests(3);
    for (auto &request : requests) {
        request.opcode = Transport::TransferRequest::WRITE;
        request.source = source;
        request.length = kLength;
        request.target_id = LOCAL_SEGMENT_ID;
    }
    requests[0].target_offset =
        reinterpret_cast<uint64_t>(local_target_0);
    requests[1].target_id = kRemoteSegment;
    requests[1].target_offset = kRemoteAddress;
    requests[2].target_offset =
        reinterpret_cast<uint64_t>(local_target_2);

    auto batch_id = transport.allocateBatchID(requests.size());
    auto submit_status = transport.submitTransfer(batch_id, requests);
    ASSERT_FALSE(submit_status.ok());
    ASSERT_TRUE(submit_status.IsMemory());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<Transport::TransferStatusEnum> expected_statuses = {
        Transport::TransferStatusEnum::COMPLETED,
        Transport::TransferStatusEnum::FAILED,
        Transport::TransferStatusEnum::COMPLETED,
    };
    for (size_t task_id = 0; task_id < requests.size(); ++task_id) {
        Transport::TransferStatus status;
        ASSERT_EQ(transport.getTransferStatus(batch_id, task_id, status),
                  Status::OK());
        EXPECT_EQ(status.s, expected_statuses[task_id]);
    }
    EXPECT_EQ(transport.freeBatchID(batch_id), Status::OK());
    EXPECT_EQ(cudaFree(local_target_2), cudaSuccess);
    EXPECT_EQ(cudaFree(local_target_0), cudaSuccess);
    EXPECT_EQ(cudaFree(source), cudaSuccess);
}

}  // namespace
