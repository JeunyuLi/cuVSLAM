/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * NVIDIA software released under the NVIDIA Community License is intended to be used to enable
 * the further development of AI and robotics technologies. Such software has been designed, tested,
 * and optimized for use with NVIDIA hardware, and this License grants permission to use the software
 * solely with such hardware.
 * Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
 * modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
 * outputs generated using the software or derivative works thereof. Any code contributions that you
 * share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
 * in future releases without notice or attribution.
 * By using, reproducing, modifying, distributing, performing, or displaying any portion or element
 * of the software or derivative works thereof, you agree to be bound by this License.
 */

#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "camera/camera.h"
#include "slam/map/descriptor/st_descriptor_ops.h"
#include "slam/map/pose_graph/pose_graph.h"
#include "slam/map/spatial_index/lsi_grid.h"
#include "slam/slam/slam.h"
#include "gtest/gtest.h"

namespace test::slam {
using namespace cuvslam;
using namespace cuvslam::slam;

namespace {

class OpenGrid : public LSIGrid {
public:
  using LSIGrid::LSIGrid;
  using LSIGrid::cells_;
  using LSIGrid::landmarks_;
  using StoredLandmark = decltype(landmarks_)::mapped_type;

  HashCellId EyeCell(const Vector3T& eye) const {
    std::vector<CellId> cells;
    CellIdFromEye(eye, cells);
    EXPECT_FALSE(cells.empty());
    return HashCellIdFromCellId(cells.front());
  }
};

struct Cameras {
  std::vector<std::unique_ptr<camera::ICameraModel>> models;
  camera::Rig rig;
};

Cameras MakeCameras(int32_t count) {
  Cameras cameras;
  cameras.rig.num_cameras = count;
  for (int32_t i = 0; i < count; ++i) {
    cameras.models.push_back(camera::CreateCameraModel(Vector2T(640, 480), Vector2T(320, 240), Vector2T(320, 240),
                                                       Distortion::Model::Pinhole, nullptr, 0));
    cameras.rig.intrinsics[i] = cameras.models.back().get();
    cameras.rig.camera_from_rig[i].setIdentity();
    cameras.rig.camera_from_rig[i].translation().x() = static_cast<float>(i) * 0.05f;
  }
  return cameras;
}

Isometry3T StepRight(float meters) {
  Isometry3T step = Isometry3T::Identity();
  step.translation().x() = meters;
  return step;
}

std::set<std::pair<KeyFrameId, KeyFrameId>> Edges(const PoseGraph& graph, const std::vector<KeyFrameId>& ids) {
  std::set<std::pair<KeyFrameId, KeyFrameId>> edges;
  for (const KeyFrameId id : ids) {
    graph.QueryKeyframeEdges(id, [&](KeyFrameId from, KeyFrameId to, const Isometry3T&, const Matrix6T&) {
      edges.emplace(from, to);
    });
  }
  return edges;
}

}  // namespace

TEST(MultiChainTest, AddKeyframeAfterDoesNotMoveTheHead) {
  PoseGraph graph;
  PoseGraphHypothesis hypothesis;
  const PoseGraphKeyframeInfo info;
  Isometry3T relative = Isometry3T::Identity();

  EXPECT_EQ(graph.AddKeyframeAfter(InvalidKeyFrameId, hypothesis, &relative, nullptr, "", info), InvalidKeyFrameId);
  EXPECT_EQ(graph.GetKeyframeCount(), 0u);

  const KeyFrameId orphan = graph.AddKeyframeAfter(InvalidKeyFrameId, hypothesis, nullptr, nullptr, "", info);
  EXPECT_NE(orphan, InvalidKeyFrameId);
  KeyFrameId head = InvalidKeyFrameId;
  EXPECT_FALSE(graph.GetHeadKeyframe(head));
  EXPECT_TRUE(Edges(graph, {orphan}).empty());
}

TEST(MultiChainTest, ThreeChainsStaySeparate) {
  const Cameras head_cameras = MakeCameras(1);
  const Cameras wrist_cameras = MakeCameras(1);
  const Cameras other_wrist = MakeCameras(1);
  LocalizerAndMapper mapper(head_cameras.rig, FeatureDescriptorType::kNone, true);
  mapper.SetActiveCameras({0});

  const Isometry3T step = StepRight(1.f);
  VOFrameData frame;
  std::vector<KeyFrameId> head_ids;
  for (int i = 0; i < 3; ++i) {
    frame.frame_id = i;
    frame.timestamp_ns = i;
    mapper.AddKeyframe(step, frame, Images());
    KeyFrameId head = InvalidKeyFrameId;
    ASSERT_TRUE(mapper.GetMap().GetPoseGraph().GetHeadKeyframe(head));
    head_ids.push_back(head);
  }
  const Isometry3T pose_before = mapper.GetCurrentPose();
  const KeyFrameId head_before = head_ids.back();
  EXPECT_NEAR(pose_before.translation().x(), 3.f, 1e-4f);

  const size_t count_before = mapper.GetMap().GetPoseGraph().GetKeyframeCount();
  EXPECT_EQ(mapper.AddDeviceKeyframe(0, wrist_cameras.rig, Isometry3T::Identity(), frame, Images()),
            InvalidKeyFrameId);
  EXPECT_EQ(mapper.GetMap().GetPoseGraph().GetKeyframeCount(), count_before);
  EXPECT_EQ(mapper.GetDeviceChainTail(1), InvalidKeyFrameId);

  std::vector<KeyFrameId> first_ids;
  std::vector<KeyFrameId> second_ids;
  for (int i = 0; i < 2; ++i) {
    frame.frame_id = 10 + i;
    frame.timestamp_ns = 10 + i;
    const Isometry3T pose = StepRight(static_cast<float>(i));
    first_ids.push_back(mapper.AddDeviceKeyframe(1, wrist_cameras.rig, pose, frame, Images()));
    second_ids.push_back(mapper.AddDeviceKeyframe(2, other_wrist.rig, pose, frame, Images()));
    ASSERT_NE(first_ids.back(), InvalidKeyFrameId);
    ASSERT_NE(second_ids.back(), InvalidKeyFrameId);
  }

  KeyFrameId head_after = InvalidKeyFrameId;
  ASSERT_TRUE(mapper.GetMap().GetPoseGraph().GetHeadKeyframe(head_after));
  EXPECT_EQ(head_after, head_before);
  EXPECT_TRUE(pose_before.isApprox(mapper.GetCurrentPose()));
  EXPECT_EQ(mapper.GetDeviceChainTail(1), first_ids.back());
  EXPECT_EQ(mapper.GetDeviceChainTail(2), second_ids.back());

  std::set<KeyFrameId> unique_ids(head_ids.begin(), head_ids.end());
  unique_ids.insert(first_ids.begin(), first_ids.end());
  unique_ids.insert(second_ids.begin(), second_ids.end());
  EXPECT_EQ(unique_ids.size(), head_ids.size() + first_ids.size() + second_ids.size());

  const PoseGraph& graph = mapper.GetMap().GetPoseGraph();
  const auto head_edges = Edges(graph, head_ids);
  const auto first_edges = Edges(graph, first_ids);
  const auto second_edges = Edges(graph, second_ids);
  EXPECT_EQ(head_edges, (std::set<std::pair<KeyFrameId, KeyFrameId>>{{head_ids[0], head_ids[1]},
                                                                     {head_ids[1], head_ids[2]}}));
  EXPECT_EQ(first_edges, (std::set<std::pair<KeyFrameId, KeyFrameId>>{{first_ids[0], first_ids[1]}}));
  EXPECT_EQ(second_edges, (std::set<std::pair<KeyFrameId, KeyFrameId>>{{second_ids[0], second_ids[1]}}));

  const Cameras two_cameras = MakeCameras(2);
  const size_t count_after = graph.GetKeyframeCount();
  EXPECT_EQ(mapper.AddDeviceKeyframe(1, two_cameras.rig, Isometry3T::Identity(), frame, Images()), InvalidKeyFrameId);
  EXPECT_EQ(graph.GetKeyframeCount(), count_after);
  EXPECT_EQ(mapper.GetDeviceChainTail(1), first_ids.back());
}

TEST(MultiChainTest, NullQueryRigMatchesTheStoredRig) {
  const Cameras cameras = MakeCameras(1);
  STDescriptorOps ops(20, 0);
  OpenGrid grid(ops, cameras.rig, 0.25f, 0);

  OpenGrid::StoredLandmark landmark;
  LandmarkInKeyframe observation;
  observation.keyframe_id = 0;
  observation.has_link = true;
  observation.has_xyz = true;
  observation.xyz_in_keyframe = Vector3T(0.f, 0.f, 2.f);
  landmark.keyframes.push_back(observation);
  grid.landmarks_[1] = landmark;
  grid.cells_[grid.EyeCell(Vector3T::Zero())].landmarks_in_cell = {1};

  PoseGraphHypothesis hypothesis;
  hypothesis.SetKeyframePose(0, Isometry3T::Identity());
  const LSIGrid::QueryOptions options;

  const auto collect = [&](const camera::Rig* query_rig) {
    std::vector<LandmarkId> ids;
    grid.QueryLandmarksByCameraPose(
        Isometry3T::Identity(), {0}, hypothesis, options, [&](LandmarkId id) { ids.push_back(id); }, query_rig);
    return ids;
  };

  const std::vector<LandmarkId> with_null = collect(nullptr);
  const std::vector<LandmarkId> with_stored = collect(&cameras.rig);
  EXPECT_EQ(with_null, with_stored);
  EXPECT_EQ(with_null, std::vector<LandmarkId>({1}));

  camera::Rig shifted = cameras.rig;
  shifted.camera_from_rig[0].translation().z() = -10.f;
  EXPECT_TRUE(collect(&shifted).empty());
}

}  // namespace test::slam
