"""RTMPose3d variant for models with a baked-in decoder.

RabbitDaisuke's RTMW3D-l ONNX export outputs keypoints (1,133,3) — crop-pixel
xy + root-relative z in meters — plus scores (1,133), with no simcc heads.
rtmlib's RTMPose3d cannot consume that (it decodes simcc_x/y/z), so this
subclass reproduces the pipeline around the model: same affine preprocessing,
inverse-affine for the 2D keypoints, same 4-value return contract
(keypoints, scores, simcc, kpt2d) that rtmlib's PoseTracker expects from a
class literally named ``RTMPose3d``.
"""

import numpy as np

from rtmlib.tools.pose_estimation.rtmpose3d import RTMPose3d as _RTMPose3d


class RTMPose3d(_RTMPose3d):  # name matters: PoseTracker checks __name__
    def __call__(self, image: np.ndarray, bboxes: list = []):
        if len(bboxes) == 0:
            bboxes = [[0, 0, image.shape[1], image.shape[0]]]

        kpts_all, scores_all, k2d_all = [], [], []
        for bbox in bboxes:
            img, center, scale = self.preprocess(image, bbox)
            outputs = self.inference(img)
            kpts = outputs[0][0]    # (133, 3): crop px xy + z in meters
            score = outputs[1][0]   # (133,)
            kpt2d = (kpts[:, :2] / self.model_input_size * scale
                     + center - 0.5 * scale)
            kpts_all.append(kpts[None])
            scores_all.append(score[None])
            k2d_all.append(kpt2d[None])

        return (np.concatenate(kpts_all), np.concatenate(scores_all), None,
                np.concatenate(k2d_all))
