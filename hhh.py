import torch
pt_path = "/data/ll/zn/PoseTrack21-main/result/000342_mpii_test/000342_mpii_test/preprocess/bbx.pt"
data = torch.load(pt_path, map_location="cpu")

print(f"bbx.pt : {type(data)}")
if isinstance(data, dict):
    print(f"dict key: {list(data.keys())}")  
    first_key = list(data.keys())[0]
    print(f"key'{first_key}' : {data[first_key].shape}")
elif isinstance(data, torch.Tensor):
    print(f"Tensor : {data.shape}")
