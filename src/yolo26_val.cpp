#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "task/yolo26.h"
#include "utils/logging.h"

struct Box
{
    float x1;
    float y1;
    float x2;
    float y2;
    int cls;
    float conf;
};

struct Pred
{
    int image_id;
    float conf;
    Box box;
};

struct GtBox
{
    int image_id;
    Box box;
};

static bool IsDir(const std::string &path)
{
    struct stat st;
    if (stat(path.c_str(), &st) != 0)
    {
        return false;
    }
    return S_ISDIR(st.st_mode);
}

static std::string JoinPath(const std::string &a, const std::string &b)
{
    if (a.empty())
    {
        return b;
    }
    if (a.back() == '/')
    {
        return a + b;
    }
    return a + "/" + b;
}

static bool HasImageExt(const std::string &name)
{
    auto pos = name.find_last_of('.');
    if (pos == std::string::npos)
    {
        return false;
    }
    std::string ext = name.substr(pos + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp";
}

static void ListImagesRecursive(const std::string &dir, std::vector<std::string> &images)
{
    DIR *pDir = opendir(dir.c_str());
    if (pDir == nullptr)
    {
        return;
    }
    struct dirent *pFile = nullptr;
    while ((pFile = readdir(pDir)) != nullptr)
    {
        const char *name = pFile->d_name;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0)
        {
            continue;
        }
        std::string full = JoinPath(dir, name);
        if (IsDir(full))
        {
            ListImagesRecursive(full, images);
        }
        else if (HasImageExt(name))
        {
            images.push_back(full);
        }
    }
    closedir(pDir);
}

static std::string ReplaceFirst(const std::string &s, const std::string &from, const std::string &to)
{
    size_t pos = s.find(from);
    if (pos == std::string::npos)
    {
        return s;
    }
    std::string out = s;
    out.replace(pos, from.size(), to);
    return out;
}

static std::string ImageToLabelPath(const std::string &img_path)
{
    std::string label_path = ReplaceFirst(img_path, "/images/", "/labels/");
    size_t pos = label_path.find_last_of('.');
    if (pos != std::string::npos)
    {
        label_path = label_path.substr(0, pos) + ".txt";
    }
    return label_path;
}

static std::string RelLabelPath(const std::string &img_path, const std::string &images_dir, const std::string &labels_dir)
{
    if (img_path.find(images_dir) == 0)
    {
        std::string rel = img_path.substr(images_dir.size());
        if (!rel.empty() && rel[0] == '/')
        {
            rel = rel.substr(1);
        }
        std::string label_path = JoinPath(labels_dir, rel);
        size_t pos = label_path.find_last_of('.');
        if (pos != std::string::npos)
        {
            label_path = label_path.substr(0, pos) + ".txt";
        }
        return label_path;
    }
    return ImageToLabelPath(img_path);
}

static bool LoadLabels(const std::string &label_path, int img_w, int img_h, std::vector<Box> &gt_boxes)
{
    FILE *fp = fopen(label_path.c_str(), "r");
    if (!fp)
    {
        return false;
    }
    int cls = 0;
    float cx = 0, cy = 0, w = 0, h = 0;
    while (fscanf(fp, "%d %f %f %f %f", &cls, &cx, &cy, &w, &h) == 5)
    {
        float bw = w * img_w;
        float bh = h * img_h;
        float x1 = (cx * img_w) - bw / 2.0f;
        float y1 = (cy * img_h) - bh / 2.0f;
        float x2 = x1 + bw;
        float y2 = y1 + bh;
        Box b{ x1, y1, x2, y2, cls, 1.0f };
        gt_boxes.push_back(b);
    }
    fclose(fp);
    return true;
}

static float IoU(const Box &a, const Box &b)
{
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    float uni = area_a + area_b - inter;
    if (uni <= 0.0f)
    {
        return 0.0f;
    }
    return inter / uni;
}

static double ComputeAP(const std::vector<int> &tp, const std::vector<int> &fp, int gt_count)
{
    if (gt_count == 0)
    {
        return 0.0;
    }
    std::vector<double> precisions(tp.size());
    std::vector<double> recalls(tp.size());

    int cum_tp = 0;
    int cum_fp = 0;
    for (size_t i = 0; i < tp.size(); ++i)
    {
        cum_tp += tp[i];
        cum_fp += fp[i];
        double prec = (cum_tp + cum_fp) > 0 ? double(cum_tp) / double(cum_tp + cum_fp) : 0.0;
        double rec = double(cum_tp) / double(gt_count);
        precisions[i] = prec;
        recalls[i] = rec;
    }

    // 101-point interpolation
    double ap = 0.0;
    for (int r = 0; r <= 100; ++r)
    {
        double recall_thresh = r / 100.0;
        double p = 0.0;
        for (size_t i = 0; i < tp.size(); ++i)
        {
            if (recalls[i] >= recall_thresh)
            {
                p = std::max(p, precisions[i]);
            }
        }
        ap += p;
    }
    ap /= 101.0;
    return ap;
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        printf("Usage: %s <model.rknn> <dataset_root> [split]\n", argv[0]);
        printf("Example: %s ./weights/yolo26s.int.rknn ./datasets/coco128 val\n", argv[0]);
        return -1;
    }

    const char *model_file = argv[1];
    std::string dataset_root = argv[2];
    std::string split = argc > 3 ? argv[3] : "val";

    std::string images_dir = JoinPath(dataset_root, "images");
    std::string labels_dir = JoinPath(dataset_root, "labels");
    if (IsDir(JoinPath(images_dir, split)))
    {
        images_dir = JoinPath(images_dir, split);
    }
    if (IsDir(JoinPath(labels_dir, split)))
    {
        labels_dir = JoinPath(labels_dir, split);
    }

    std::vector<std::string> image_paths;
    ListImagesRecursive(images_dir, image_paths);
    if (image_paths.empty())
    {
        NN_LOG_ERROR("No images found under %s", images_dir.c_str());
        return -1;
    }

    Yolo26 yolo;
    if (yolo.LoadModel(model_file) != NN_SUCCESS)
    {
        NN_LOG_ERROR("Load model failed: %s", model_file);
        return -1;
    }

    const int max_classes = 80;
    std::vector<std::vector<Pred>> preds_by_class(max_classes);
    std::vector<std::vector<GtBox>> gts_by_class(max_classes);

    double total_pre_ms = 0.0;
    double total_inf_ms = 0.0;
    double total_post_ms = 0.0;
    int total_images = 0;

    for (int img_id = 0; img_id < (int)image_paths.size(); ++img_id)
    {
        const std::string &img_path = image_paths[img_id];
        cv::Mat img = cv::imread(img_path);
        if (img.empty())
        {
            NN_LOG_WARNING("Failed to read image: %s", img_path.c_str());
            continue;
        }

        std::vector<Detection> dets;
        YoloTiming timing;
        yolo.RunWithTiming(img, dets, timing);

        total_pre_ms += timing.preprocess_ms;
        total_inf_ms += timing.inference_ms;
        total_post_ms += timing.postprocess_ms;
        total_images++;

        for (const auto &d : dets)
        {
            if (d.class_id < 0 || d.class_id >= max_classes)
            {
                continue;
            }
            Box b;
            b.x1 = float(d.box.x);
            b.y1 = float(d.box.y);
            b.x2 = float(d.box.x + d.box.width);
            b.y2 = float(d.box.y + d.box.height);
            b.cls = d.class_id;
            b.conf = d.confidence;
            preds_by_class[d.class_id].push_back(Pred{img_id, d.confidence, b});
        }

        std::string label_path = RelLabelPath(img_path, images_dir, labels_dir);

        std::vector<Box> gt_boxes;
        LoadLabels(label_path, img.cols, img.rows, gt_boxes);
        for (const auto &gt : gt_boxes)
        {
            if (gt.cls < 0 || gt.cls >= max_classes)
            {
                continue;
            }
            gts_by_class[gt.cls].push_back(GtBox{img_id, gt});
        }
    }

    std::vector<double> iou_thresholds;
    for (int i = 0; i < 10; ++i)
    {
        iou_thresholds.push_back(0.50 + 0.05 * i);
    }

    double map_50_95 = 0.0;
    int valid_classes = 0;

    for (int cls = 0; cls < max_classes; ++cls)
    {
        const auto &preds = preds_by_class[cls];
        const auto &gts = gts_by_class[cls];
        if (gts.empty())
        {
            continue;
        }
        valid_classes++;

        std::vector<Pred> preds_sorted = preds;
        std::sort(preds_sorted.begin(), preds_sorted.end(), [](const Pred &a, const Pred &b)
                  { return a.conf > b.conf; });

        double ap_sum = 0.0;
        for (double iou_th : iou_thresholds)
        {
            std::vector<int> tp(preds_sorted.size(), 0);
            std::vector<int> fp(preds_sorted.size(), 0);

            std::vector<int> matched(gts.size(), 0);

            for (size_t i = 0; i < preds_sorted.size(); ++i)
            {
                const auto &p = preds_sorted[i];
                float best_iou = 0.0f;
                int best_gt = -1;
                for (size_t j = 0; j < gts.size(); ++j)
                {
                    if (gts[j].image_id != p.image_id)
                    {
                        continue;
                    }
                    float iou = IoU(p.box, gts[j].box);
                    if (iou > best_iou)
                    {
                        best_iou = iou;
                        best_gt = (int)j;
                    }
                }

                if (best_gt >= 0 && best_iou >= iou_th && matched[best_gt] == 0)
                {
                    tp[i] = 1;
                    matched[best_gt] = 1;
                }
                else
                {
                    fp[i] = 1;
                }
            }

            double ap = ComputeAP(tp, fp, (int)gts.size());
            ap_sum += ap;
        }

        map_50_95 += ap_sum / iou_thresholds.size();
    }

    if (valid_classes > 0)
    {
        map_50_95 /= valid_classes;
    }

    double avg_pre = total_images > 0 ? total_pre_ms / total_images : 0.0;
    double avg_inf = total_images > 0 ? total_inf_ms / total_images : 0.0;
    double avg_post = total_images > 0 ? total_post_ms / total_images : 0.0;

    printf("mAP50-95: %.6f\n", map_50_95);
    printf("avg_preprocess_ms: %.3f\n", avg_pre);
    printf("avg_inference_ms: %.3f\n", avg_inf);
    printf("avg_postprocess_ms: %.3f\n", avg_post);

    return 0;
}
