import cv2
import numpy as np
import copy
import matplotlib.pyplot as plt
from typing import Any, List
"""GMC Module"""


class GMC:

    def __init__(self, method='orb', downscale=2, verbose=None, grayscale=True):
        super(GMC, self).__init__()

        self.method = method
        self.grayscale = grayscale
        self.downscale = max(1, int(downscale))

        if self.method == 'orb':
            self.detector = cv2.FastFeatureDetector_create(20)
            self.extractor = cv2.ORB_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        elif self.method == 'sift':
            self.detector = cv2.SIFT_create(nOctaveLayers=3, contrastThreshold=0.02, edgeThreshold=20)
            self.extractor = cv2.SIFT_create(nOctaveLayers=3, contrastThreshold=0.02, edgeThreshold=20)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        elif self.method == 'ecc':
            number_of_iterations = 100
            termination_eps = 1e-5
            self.warp_mode = cv2.MOTION_EUCLIDEAN
            self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, number_of_iterations, termination_eps)

        elif self.method == 'file' or self.method == 'files':
            seqName = verbose[0]
            ablation = verbose[1]
            if ablation:
                filePath = r'tracker/GMC_files/MOT17_ablation'
            else:
                filePath = r'tracker/GMC_files/MOTChallenge'

            if '-FRCNN' in seqName:
                seqName = seqName[:-6]
            elif '-DPM' in seqName:
                seqName = seqName[:-4]
            elif '-SDP' in seqName:
                seqName = seqName[:-4]

            self.gmcFile = open(filePath + '/GMC-' + seqName + '.txt', 'r')

            if self.gmcFile is None:
                raise ValueError('Error: Unable to open GMC file in directory:' + filePath)
        elif self.method == 'none' or self.method == 'None':
            self.method = 'none'
        else:
            raise ValueError('Error: Unknown CMC method:' + method)

        self.prevFrame = None
        self.prevKeyPoints = None
        self.prevDescriptors = None

        self.initializedFirstFrame = False

    def apply(self, raw_frame, detections=None):
        if self.method == 'orb' or self.method == 'sift':
            return self.applyFeaures(raw_frame, detections)
        elif self.method == 'ecc':
            return self.applyEcc(raw_frame, detections)
        elif self.method == 'file':
            return self.applyFile(raw_frame, detections)
        elif self.method == 'none':
            return np.eye(2, 3)
        else:
            return np.eye(2, 3)

    def applyEcc(self, raw_frame, detections=None):

        # Initialize
        height, width, _ = raw_frame.shape
        frame = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        H = np.eye(2, 3, dtype=np.float32)

        # Downscale image (TODO: consider using pyramids)
        if self.downscale > 1.0:
            frame = cv2.GaussianBlur(frame, (3, 3), 1.5)
            frame = cv2.resize(frame, (width // self.downscale, height // self.downscale))
            width = width // self.downscale
            height = height // self.downscale

        # Handle first frame
        if not self.initializedFirstFrame:
            # Initialize data
            self.prevFrame = frame.copy()

            # Initialization done
            self.initializedFirstFrame = True

            return H

        # Run the ECC algorithm. The results are stored in warp_matrix.
        # (cc, H) = cv2.findTransformECC(self.prevFrame, frame, H, self.warp_mode, self.criteria)
        try:
            (cc, H) = cv2.findTransformECC(self.prevFrame, frame, H, self.warp_mode, self.criteria, None, 1)
        except Exception as e:
            print(f'Warning: find transform failed. Set warp as identity, {e}')

        return H

    def applyFeaures(self, raw_frame, detections=None):

        # Initialize
        height, width, _ = raw_frame.shape
        if self.grayscale:
            frame = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        H = np.eye(2, 3)

        # Downscale image (TODO: consider using pyramids)
        if self.downscale > 1.0:
            # frame = cv2.GaussianBlur(frame, (3, 3), 1.5)
            frame = cv2.resize(frame, (width // self.downscale, height // self.downscale))
            width = width // self.downscale
            height = height // self.downscale

        # find the keypoints
        mask = np.zeros_like(frame)
        # mask[int(0.05 * height): int(0.95 * height), int(0.05 * width): int(0.95 * width)] = 255
        mask[int(0.02 * height):int(0.98 * height), int(0.02 * width):int(0.98 * width)] = 255
        if detections is not None:
            for det in detections:
                tlbr = (det[:4] / self.downscale).astype(np.int_)
                mask[tlbr[1]:tlbr[3], tlbr[0]:tlbr[2]] = 0

        keypoints = self.detector.detect(frame, mask)

        # compute the descriptors
        keypoints, descriptors = self.extractor.compute(frame, keypoints)

        # Handle first frame
        if not self.initializedFirstFrame:
            # Initialize data
            self.prevFrame = frame.copy()
            self.prevKeyPoints = copy.copy(keypoints)
            self.prevDescriptors = copy.copy(descriptors)

            # Initialization done
            self.initializedFirstFrame = True

            return H

        # ==============================================
        # 关键修复：判断描述子是否为空，为空直接跳过匹配
        # ==============================================
        if self.prevDescriptors is None or descriptors is None:
            # 没有特征点，无法计算运动，直接返回单位矩阵（不补偿）
            self.prevFrame = frame.copy()
            return np.eye(3, dtype=np.float32)

        if len(self.prevDescriptors) == 0 or len(descriptors) == 0:
            self.prevFrame = frame.copy()
            return np.eye(3, dtype=np.float32)

        # Match descriptors.
        knnMatches = self.matcher.knnMatch(self.prevDescriptors, descriptors, 2)

        # Filtered matches based on smallest spatial distance
        matches = []
        spatialDistances = []

        maxSpatialDistance = 0.25 * np.array([width, height])

        # Handle empty matches case
        if len(knnMatches) == 0:
            # Store to next iteration
            self.prevFrame = frame.copy()
            self.prevKeyPoints = copy.copy(keypoints)
            self.prevDescriptors = copy.copy(descriptors)

            return H

        # for m, n in knnMatches:
        for match_pair in knnMatches:
            if len(match_pair) < 2:  # 关键：过滤不满足k=2的匹配
                continue
            m, n = match_pair  # 现在安全拆包
            if m.distance < 0.9 * n.distance:
                prevKeyPointLocation = self.prevKeyPoints[m.queryIdx].pt
                currKeyPointLocation = keypoints[m.trainIdx].pt

                spatialDistance = (prevKeyPointLocation[0] - currKeyPointLocation[0],
                                   prevKeyPointLocation[1] - currKeyPointLocation[1])

                if (np.abs(spatialDistance[0]) < maxSpatialDistance[0]) and \
                        (np.abs(spatialDistance[1]) < maxSpatialDistance[1]):
                    spatialDistances.append(spatialDistance)
                    matches.append(m)

        meanSpatialDistances = np.mean(spatialDistances, 0)
        stdSpatialDistances = np.std(spatialDistances, 0)

        inliesrs = (spatialDistances - meanSpatialDistances) < 2.5 * stdSpatialDistances

        goodMatches = []
        prevPoints = []
        currPoints = []
        for i in range(len(matches)):
            if inliesrs[i, 0] and inliesrs[i, 1]:
                goodMatches.append(matches[i])
                prevPoints.append(self.prevKeyPoints[matches[i].queryIdx].pt)
                currPoints.append(keypoints[matches[i].trainIdx].pt)

        prevPoints = np.array(prevPoints)
        currPoints = np.array(currPoints)

        # Draw the keypoint matches on the output image
        if 0:
            matches_img = np.hstack((self.prevFrame, frame))
            matches_img = cv2.cvtColor(matches_img, cv2.COLOR_GRAY2BGR)
            W = np.size(self.prevFrame, 1)
            for m in goodMatches:
                prev_pt = np.array(self.prevKeyPoints[m.queryIdx].pt, dtype=np.int_)
                curr_pt = np.array(keypoints[m.trainIdx].pt, dtype=np.int_)
                curr_pt[0] += W
                color = np.random.randint(0, 255, (3, ))
                color = (int(color[0]), int(color[1]), int(color[2]))

                matches_img = cv2.line(matches_img, prev_pt, curr_pt, tuple(color), 1, cv2.LINE_AA)
                matches_img = cv2.circle(matches_img, prev_pt, 2, tuple(color), -1)
                matches_img = cv2.circle(matches_img, curr_pt, 2, tuple(color), -1)

            plt.figure()
            plt.imshow(matches_img)
            plt.show()

        # Find rigid matrix
        if (np.size(prevPoints, 0) > 4) and (np.size(prevPoints, 0) == np.size(prevPoints, 0)):
            H, inliesrs = cv2.estimateAffinePartial2D(prevPoints, currPoints, cv2.RANSAC)

            # Handle downscale
            if self.downscale > 1.0:
                H[0, 2] *= self.downscale
                H[1, 2] *= self.downscale
        else:
            print('Warning: not enough matching points')

        # Store to next iteration
        self.prevFrame = frame.copy()
        self.prevKeyPoints = copy.copy(keypoints)
        self.prevDescriptors = copy.copy(descriptors)

        return H

    def applyFile(self, raw_frame, detections=None):
        line = self.gmcFile.readline()
        tokens = line.split('\t')
        H = np.eye(2, 3, dtype=np.float_)
        H[0, 0] = float(tokens[1])
        H[0, 1] = float(tokens[2])
        H[0, 2] = float(tokens[3])
        H[1, 0] = float(tokens[4])
        H[1, 1] = float(tokens[5])
        H[1, 2] = float(tokens[6])

        return H

    # @staticmethod
    # def multi_gmc(stracks, H=np.eye(2, 3)):
    #     """GMC module prediction.

    #     :param stracks: List[Strack]
    #     """
    #     if len(stracks) > 0:
    #         multi_mean = np.asarray([st.motion_model.kf.x.copy() for st in stracks])
    #         multi_covariance = np.asarray([st.motion_model.kf.P for st in stracks])

    #         R = H[:2, :2]
    #         R8x8 = np.kron(np.eye(4, dtype=float), R)
    #         t = H[:2, 2]

    #         for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
    #             mean = R8x8.dot(mean)
    #             mean[:2] += t
    #             cov = R8x8.dot(cov).dot(R8x8.transpose())

    #             stracks[i].motion_model.kf.x = mean
    #             stracks[i].motion_model.kf.P = cov

    @staticmethod
    def multi_gmc(stracks: List[Any], H: np.ndarray = np.eye(2, 3)) -> None:
        """GMC module prediction. Only for xywh.

        order_by_dim: State order.
        If False, then `x` is ordered as
            [cx, cy, w, h, vx, vy, vw, vh].T
        else `x` is ordered as [cx, vx, cy, vy, w, vw, h, vh].T. Defaults to False.

        Args:
            stracks (List[Any]): _description_
            H (np.ndarray, optional): _description_. Defaults to np.eye(2, 3).
        """

        if len(stracks) > 0:
            multi_mean = []
            multi_covariance = []
            for st in stracks:
                x = st.motion_model.kf.x
                P = st.motion_model.kf.P
                multi_mean.append(x.copy())
                multi_covariance.append(P)
            multi_mean = np.array(multi_mean)
            multi_covariance = np.array(multi_covariance)
            state_dim = multi_mean.shape[1]

            order_by_dim = stracks[0].motion_model.order_by_dim
            if order_by_dim:
                # For [cx, vx, cy, vy, w, vw, h, vh].T or [cx, vx, ax, cy, vy, ay, ...].T
                a, b, tx = H[0]  # x-axis: a*x + b*y
                c, d, ty = H[1]  # y-axis: c*x + d*y
                Rmat = np.zeros((state_dim, state_dim), dtype=np.float64)

                if state_dim == 8:
                    # [cx, vx, cy, vy, w, vw, h, vh].T
                    idx_x_group = [0, 1, 4, 5]  # x-axis (cx/vx/w/vw)
                    idx_y_group = [2, 3, 6, 7]  # y-axis(cy/vy/h/vh)
                    cross_map = [2, 3, 6, 7]
                    Rmat[idx_x_group, idx_x_group] = a
                    Rmat[idx_x_group, cross_map] = b
                    Rmat[idx_y_group, idx_x_group] = c
                    Rmat[idx_y_group, idx_y_group] = d

                    multi_mean = multi_mean @ Rmat.T
                    multi_mean[:, 0] += tx  # cx += tx
                    multi_mean[:, 2] += ty  # cy += ty
                elif state_dim == 12:
                    # [cx, vx, ax, cy, vy, ay, w, vw, aw, h, vh, ah].T
                    idx_x_group = [0, 1, 2, 6, 7, 8]  # x-axis (cx/vx/ax/w/vw/aw)
                    idx_y_group = [3, 4, 5, 9, 10, 11]  # y-axis (cy/vy/ay/h/vh/ah)
                    cross_map = [3, 4, 5, 9, 10, 11]
                    Rmat[idx_x_group, idx_x_group] = a
                    Rmat[idx_x_group, cross_map] = b
                    Rmat[idx_y_group, idx_x_group] = c
                    Rmat[idx_y_group, idx_y_group] = d
                    multi_mean = multi_mean @ Rmat.T
                    multi_mean[:, 0] += tx  # cx += tx
                    multi_mean[:, 3] += ty  # cy += ty

            else:
                # For [cx, cy, w, h, cx', cy', vw, vh].T
                R_2x2 = H[:2, :2]
                t_2d = H[:2, 2]
                Rmat = np.kron(np.eye(4, dtype=np.float64), R_2x2)
                multi_mean = multi_mean @ Rmat.T
                multi_mean[:, :2] += t_2d

            # Forced positive definite after covariance transformation (symmetric + small epsilon correction)
            multi_covariance = Rmat @ multi_covariance @ Rmat.T
            multi_covariance = (multi_covariance + np.transpose(multi_covariance, (0, 2, 1))) / 2  # symmetric
            multi_covariance += np.eye(state_dim, dtype=np.float64) * 1e-6  # + small epsilon correction

            for i, st in enumerate(stracks):
                st.motion_model.kf.x = multi_mean[i]
                st.motion_model.kf.P = multi_covariance[i]
