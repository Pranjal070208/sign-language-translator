import os
import pickle
import mediapipe as mp
import cv2

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Change path if needed
DATA_DIR = r"./data"

data = []
labels = []

for dir_ in sorted(os.listdir(DATA_DIR)):
    dir_path = os.path.join(DATA_DIR, dir_)
    if not os.path.isdir(dir_path):
        continue  # skip files

    print(f"\n🔍 Processing folder: {dir_}")

    image_files = os.listdir(dir_path)
    total_images = len(image_files)
    print(f"🖼️ Total images: {total_images}")

    for idx, img_file in enumerate(image_files):
        try:
            img_path = os.path.join(dir_path, img_file)
            img = cv2.imread(img_path)

            if img is None:
                print(f"⚠️ Could not read image: {img_path}")
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if not results.multi_hand_landmarks:
                print(f"❌ No hand detected in: {img_file}")
                continue

            data_aux = []
            x_ = []
            y_ = []

            for hand_landmarks in results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    x_.append(landmark.x)
                    y_.append(landmark.y)

                for landmark in hand_landmarks.landmark:
                    data_aux.append(landmark.x - min(x_))
                    data_aux.append(landmark.y - min(y_))

            data.append(data_aux)
            labels.append(dir_)

        except Exception as e:
            print(f"💥 Error processing {img_file}: {e}")

        if idx % 50 == 0:
            print(f"✅ Processed {idx}/{total_images} images in {dir_}")

print(f"\n✅ Total samples collected: {len(data)}")

if data:
    with open('data.pickle', 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)
    print("📦 data.pickle saved successfully!")
else:
    print("❌ No data saved. Please check input directory and image quality.")
