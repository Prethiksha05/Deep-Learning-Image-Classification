import os

train_path = "dataset/seg_train"
test_path = "dataset/seg_test"

classes = os.listdir(train_path)

print("Classes:")
for class_name in classes:
    print(class_name)

print("\nTraining Images:")
for class_name in classes:
    path = os.path.join(train_path, class_name)
    count = len(os.listdir(path))
    print(class_name, ":", count)

print("\nTesting Images:")
for class_name in classes:
    path = os.path.join(test_path, class_name)
    count = len(os.listdir(path))
    print(class_name, ":", count)