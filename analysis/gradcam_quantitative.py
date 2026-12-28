"""P0 (h): quantitative Grad-CAM evaluation on ALL test images (R3 #15, R1 saliency comment).

No image is displayed or selected. For the fold-1 model of real-only and combined-with-LoRA
10:1 (heads A/G, seed 42):
  deletion / insertion AUC (Petsiuk et al., RISE): predicted-class probability while the
    most salient pixels are progressively replaced by a blurred copy (deletion) or restored
    onto it (insertion), compared with a random pixel order on the same image;
  model-randomisation sanity check (Adebayo et al.): Spearman correlation between the
    Grad-CAM map of the trained model and of the same model with re-initialised dense head.
CPU only. Output: gradcam_quantitative.json.
"""
import json
import os
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter
from scipy.stats import spearmanr

tf.config.threading.set_intra_op_parallelism_threads(2)
HERE = Path(__file__).parent
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
HEADS = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}
STEPS = np.linspace(0, 1, 11)
RNG = np.random.default_rng(42)


def cam_model(model):
    return tf.keras.Model(model.inputs, [model.get_layer('gradcam_target').output, model.output])


def gradcam(grad_model, x, cls):
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x[None], training=False)
        score = pred[0, cls]
    grads = tape.gradient(score, conv)[0]
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * tf.reduce_mean(grads, axis=(0, 1)), axis=-1)).numpy()
    cam = np.asarray(Image.fromarray(cam.astype(np.float32)).resize((224, 224), Image.Resampling.BILINEAR))
    return cam


def curve(model, image, blurred, order, cls, mode):
    flat_img, flat_blur = image.reshape(-1, 3), blurred.reshape(-1, 3)
    batch = []
    for frac in STEPS:
        idx = order[:int(frac * len(order))]
        if mode == 'deletion':
            out = flat_img.copy()
            out[idx] = flat_blur[idx]
        else:
            out = flat_blur.copy()
            out[idx] = flat_img[idx]
        batch.append(out.reshape(224, 224, 3))
    prob = model(np.stack(batch), training=False).numpy()[:, cls]
    return float(np.trapezoid(prob, STEPS))


report = {}
for dataset in json.loads(PLAN.read_text())['datasets']:
    name = dataset['dataset_id']
    for cell in dataset['cells']:
        condition = Path(cell['dataset_root']).name
        if condition not in ('real_only', 'combined_lora_10to1'):
            continue
        folder = Path(cell['artifacts_by_head'][HEADS[name]]).parent
        with np.load(folder / 'predictions_test.npz') as z:
            paths, labels = z['paths'].tolist(), z['y_true']
        model = tf.keras.models.load_model(folder / 'fold_1' / 'best_model.keras', compile=False)
        grad_model = cam_model(model)
        randomised = tf.keras.models.clone_model(model)
        randomised.set_weights(model.get_weights())
        for layer in randomised.layers:
            if isinstance(layer, tf.keras.layers.Dense):
                kernel, bias = layer.get_weights()
                layer.set_weights([RNG.normal(0, kernel.std() + 1e-6, kernel.shape).astype(kernel.dtype), bias])
        grad_random = cam_model(randomised)
        rows = []
        for path, label in zip(paths, labels):
            img = Image.open(path).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
            image = np.asarray(img, dtype=np.float32)
            blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(10)), dtype=np.float32)
            cls = int(model(image[None], training=False).numpy().argmax())
            cam = gradcam(grad_model, image, cls)
            order = np.argsort(-cam.reshape(-1))
            random_order = RNG.permutation(len(order))
            cam_r = gradcam(grad_random, image, cls)
            rho = spearmanr(cam.reshape(-1), cam_r.reshape(-1)).statistic
            rows.append({'correct': bool(cls == label),
                         'del_cam': curve(model, image, blurred, order, cls, 'deletion'),
                         'del_rand': curve(model, image, blurred, random_order, cls, 'deletion'),
                         'ins_cam': curve(model, image, blurred, order, cls, 'insertion'),
                         'ins_rand': curve(model, image, blurred, random_order, cls, 'insertion'),
                         'rand_spearman': float(np.nan_to_num(rho))})
        arr = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
        summary = {'n_images': len(rows), 'model': 'fold_1',
                   'deletion_auc_gradcam': float(arr['del_cam'].mean()),
                   'deletion_auc_random': float(arr['del_rand'].mean()),
                   'deletion_better_than_random_share': float((arr['del_cam'] < arr['del_rand']).mean()),
                   'insertion_auc_gradcam': float(arr['ins_cam'].mean()),
                   'insertion_auc_random': float(arr['ins_rand'].mean()),
                   'insertion_better_than_random_share': float((arr['ins_cam'] > arr['ins_rand']).mean()),
                   'randomisation_spearman_median': float(np.median(arr['rand_spearman'])),
                   'randomisation_spearman_iqr': [float(np.percentile(arr['rand_spearman'], 25)),
                                                  float(np.percentile(arr['rand_spearman'], 75))]}
        report[f'{name}/{condition}'] = summary
        print(name, condition, {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}, flush=True)

(HERE / 'gradcam_quantitative.json').write_text(json.dumps(report, indent=1))
