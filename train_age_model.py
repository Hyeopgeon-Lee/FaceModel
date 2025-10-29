"""
train_age_model.py
멀티태스크 (나이 회귀 / 성별 분류 / 인종 분류)
TensorFlow 2.17 / CPU 전제
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU 강제

import glob
import random
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -------------------------------
# 설정값
# -------------------------------
DATA_DIR = "data"   # UTKFace 이미지들(.jpg.chip.jpg 등) 넣은 폴더
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20

MAX_AGE = 116.0             # 나이 정규화용
NUM_GENDER = 2              # 0=Male,1=Female
NUM_RACE = 5                # {0..4}

# 저장 경로들
SAVEDMODEL_DIR = "model/saved_multihead_model"          # TensorFlow SavedModel (model.export)
KERAS_OUTPUT   = "model/saved_multihead_model.keras"    # Keras 최신 포맷
H5_OUTPUT      = "model/multihead_model.h5"             # H5 백업
ONNX_OUTPUT    = "model/multihead_model.onnx"           # ONNX 파일


# -------------------------------
# (1) 파일명에서 age/gender/race 뽑기
#     + 이상치(레이블 이상/범위 밖) 판별
# -------------------------------
def parse_labels_from_filename(path: str):
    """
    정상 포맷 예:
      25_0_2_20170116174525125.jpg.chip.jpg
      age_gender_race_timestamp...

    토큰이 4개 미만이면 (예: age_gender_timestamp만 있는 케이스)
    -> race 정보가 없으므로 학습 제외 대상.

    반환:
      (age, gender, race)  전부 정상일 때만 값 리턴
      그렇지 않으면 (None, None, None)
    """
    base = os.path.basename(path)
    tokens = base.split("_")

    # race까지 있어야 하므로 최소 4토큰
    if len(tokens) < 4:
        return None, None, None

    # 숫자로 파싱 시도
    try:
        age = float(tokens[0])
        gender = int(tokens[1])
        race = int(tokens[2])
    except ValueError:
        return None, None, None

    # 라벨 값 안전 체크
    # 성별은 0 또는 1만 허용
    if gender not in (0, 1):
        return None, None, None

    # 인종은 0~4만 허용
    if not (0 <= race < NUM_RACE):
        return None, None, None

    # 나이 범위 체크 (0~MAX_AGE만 허용)
    if age < 0 or age > MAX_AGE:
        return None, None, None

    return age, gender, race


# -------------------------------
# (2) 이미지 로딩 함수
#     이미지 깨진 경우도 학습 제외
# -------------------------------
def load_image_if_valid(path: str):
    """
    이미지 읽고 전처리 (RGB, resize, [0,1] 스케일)
    이미지 못 읽으면 None 리턴
    """
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_rgb = img_rgb.astype("float32") / 255.0
    return img_rgb


# -------------------------------
# (3) 학습 전에 '깨끗한 리스트' 만들기
#     -> 이상치(라벨 이상 / 이미지 깨짐) 제거
# -------------------------------
def build_clean_filelist(data_dir: str):
    """
    data_dir 아래 모든 jpg류 파일 후보를 모으고
    1) 파일명 파싱 가능한지
    2) 라벨 범위 정상인지
    3) 이미지 실제로 읽히는지 / 리사이즈 되는지
    모두 통과한 파일만 유지
    """
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    raw_files = []
    for pat in patterns:
        raw_files.extend(glob.glob(os.path.join(data_dir, pat)))
    if len(raw_files) == 0:
        # data 폴더 안에 서브폴더가 있을 수도 있으니 재귀로 한 번 더
        for pat in patterns:
            raw_files.extend(glob.glob(os.path.join(data_dir, "**", pat), recursive=True))

    clean_files = []
    dropped_bad_label = 0
    dropped_bad_image = 0

    for f in raw_files:
        age, gender, race = parse_labels_from_filename(f)
        if age is None:
            # 라벨이 이상하거나 race 없는 패턴 등
            dropped_bad_label += 1
            continue

        # 실제 이미지 확인
        img = load_image_if_valid(f)
        if img is None:
            dropped_bad_image += 1
            continue

        # 여기 통과하면 정상
        clean_files.append(f)

    print("[INFO] 총 파일 수:", len(raw_files))
    print("[INFO] 사용 가능한 정상 파일:", len(clean_files))
    print("[INFO] 라벨 이상 / race 없음 / 범위 밖 등으로 버린 파일:", dropped_bad_label)
    print("[INFO] 이미지 깨져서/로드불가로 버린 파일:", dropped_bad_image)

    return clean_files


# -------------------------------
# (4) train/val 분리
# -------------------------------
def split_dataset(filelist, val_ratio=0.2, seed=42):
    random.seed(seed)
    random.shuffle(filelist)
    n_total = len(filelist)
    n_val = int(n_total * val_ratio)
    val_files = filelist[:n_val]
    train_files = filelist[n_val:]
    return train_files, val_files


# -------------------------------
# (5) tf.data 입력 파이프라인
# -------------------------------
def make_tf_dataset(filelist, batch_size, shuffle=True):
    """
    build_clean_filelist()에서 이미 필터했기 때문에
    여기서는 단순히 로딩만 하면 된다.
    그래도 방어적으로 None 나오면 기본값 넣긴 함.
    """
    paths = tf.constant(filelist)

    def _load_fn(path_tensor):
        def _py_load(p):
            # Tensor -> Python str
            p = p.numpy().decode("utf-8")

            # 이미지 로딩
            img = load_image_if_valid(p)
            if img is None:
                # 혹시라도 여기서 실패하면 dummy라도 넣자 (아주 드물게)
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)

            # 라벨 로딩 (여긴 반드시 정상이어야 함)
            age, gender, race = parse_labels_from_filename(p)
            if age is None:
                # 이 경우는 거의 안 나와야 하지만 혹시 모르니 기본값
                age = 0.0
                gender = 0
                race = 0

            # 나이 정규화 (0~1)
            age_norm = np.float32(age / MAX_AGE)
            gender = np.int32(gender)
            race = np.int32(race)

            return img, age_norm, gender, race

        img, age_norm, gender, race = tf.py_function(
            func=_py_load,
            inp=[path_tensor],
            Tout=[tf.float32, tf.float32, tf.int32, tf.int32],
        )

        img.set_shape((IMG_SIZE, IMG_SIZE, 3))
        age_norm.set_shape(())
        gender.set_shape(())
        race.set_shape(())

        features = img
        labels = {
            "age_out": age_norm,
            "gender_out": gender,
            "race_out": race,
        }
        return features, labels

    ds = tf.data.Dataset.from_tensor_slices(paths)
    if shuffle:
        ds = ds.shuffle(buffer_size=len(filelist), reshuffle_each_iteration=True)
    ds = ds.map(_load_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# -------------------------------
# (6) 모델 정의 (MobileNetV2 백본 + 멀티헤드)
# -------------------------------
def build_multihead_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    base = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )

    # 공통 feature
    x = layers.Dense(128, activation="relu")(base.output)
    x = layers.Dropout(0.3)(x)

    # age head (회귀)
    age_head = layers.Dense(64, activation="relu")(x)
    age_pred = layers.Dense(1, activation="linear", name="age_out")(age_head)

    # gender head (분류)
    gender_head = layers.Dense(64, activation="relu")(x)
    gender_pred = layers.Dense(NUM_GENDER, activation="softmax", name="gender_out")(gender_head)

    # race head (분류)
    race_head = layers.Dense(64, activation="relu")(x)
    race_pred = layers.Dense(NUM_RACE, activation="softmax", name="race_out")(race_head)

    model = keras.Model(
        inputs=base.input,
        outputs=[age_pred, gender_pred, race_pred],
        name="multihead_age_gender_race"
    )
    return model


# -------------------------------
# (7) 학습 + 저장
# -------------------------------
def train_and_save():
    # 1) 깨끗한 파일 목록 만들기
    filelist = build_clean_filelist(DATA_DIR)
    if len(filelist) == 0:
        raise RuntimeError(f"{DATA_DIR} 안에서 쓸 수 있는 이미지가 없습니다. 경로/데이터 확인하세요.")

    # 2) train / val split
    train_files, val_files = split_dataset(filelist)

    # 3) tf.data 준비
    train_ds = make_tf_dataset(train_files, BATCH_SIZE, shuffle=True)
    val_ds   = make_tf_dataset(val_files,   BATCH_SIZE, shuffle=False)

    # 4) 모델 준비
    model = build_multihead_model()
    model.summary()

    # 5) 손실/지표
    losses = {
        "age_out": keras.losses.MeanSquaredError(),
        "gender_out": keras.losses.SparseCategoricalCrossentropy(),
        "race_out": keras.losses.SparseCategoricalCrossentropy(),
    }

    metrics = {
        "age_out": [keras.metrics.MeanAbsoluteError(name="mae")],
        "gender_out": [keras.metrics.SparseCategoricalAccuracy(name="acc")],
        "race_out": [keras.metrics.SparseCategoricalAccuracy(name="acc")],
    }

    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss=losses,
        metrics=metrics
    )

    # 6) 학습
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    # 7) 저장
    os.makedirs(os.path.dirname(SAVEDMODEL_DIR), exist_ok=True)

    # (A) Keras 최신 포맷
    model.save(KERAS_OUTPUT)

    # (B) H5 백업 (원하면 OpenCV DNN에서 직접 ONNX 못 읽을 때 참고용)
    model.save(H5_OUTPUT)

    # (C) TensorFlow SavedModel 디렉토리
    # TensorFlow 2.17부터 SavedModel을 디렉토리로 내보낼 때는 save() 대신 export()
    model.export(SAVEDMODEL_DIR)

    print("[INFO] 모델 저장 완료:")
    print(" - Keras :", KERAS_OUTPUT)
    print(" - H5    :", H5_OUTPUT)
    print(" - SavedModel dir:", SAVEDMODEL_DIR)

    return model


# -------------------------------
# (8) SavedModel -> ONNX 변환
# -------------------------------
def export_to_onnx(saved_model_dir=SAVEDMODEL_DIR, onnx_output=ONNX_OUTPUT):
    import tf2onnx

    # SavedModel 로드 (model.export() 한 결과 사용)
    loaded = tf.saved_model.load(saved_model_dir)

    # 기본 signature 불러오기
    infer = loaded.signatures["serving_default"]

    # 입력 텐서 스펙 명시 (batch, h, w, c)
    spec = (
        tf.TensorSpec(
            (None, IMG_SIZE, IMG_SIZE, 3),
            tf.float32,
            name="input"
        ),
    )

    tf2onnx.convert.from_function(
        function=infer,
        input_signature=spec,
        opset=13,
        output_path=onnx_output
    )
    print(f"[INFO] ONNX 저장 완료: {onnx_output}")


# -------------------------------
# (9) main
# -------------------------------
if __name__ == "__main__":
    model = train_and_save()
    export_to_onnx()
