import argparse
import os
import requests
import shutil
import tarfile
import zipfile
from tqdm.auto import tqdm
from requests.packages.urllib3.exceptions import InsecureRequestWarning

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)


def download_posetrack_videos(download_path, video_source_url):
    os.makedirs(download_path, exist_ok=True)
    archive_path = f"{video_source_url}/posetrack18_images.tar.a"
    files = [97 + i for i in range(18)]
    split_files = []

    for i, f in enumerate(files):
        file_letter = chr(f)
        file_name = f"posetrack18_images.tar.a{file_letter}"
        save_path = os.path.join(download_path, file_name)
        split_files.append(save_path)

        if not os.path.exists(save_path):
            remote_url = f"{archive_path}{file_letter}"
            print(f"[{i + 1}/{len(files)}] 下载 {remote_url}")
            try:
                with requests.get(remote_url, stream=True, verify=False) as r:
                    total_length = int(r.headers.get("Content-Length", 0))
                    with tqdm.wrapattr(r.raw, "read", total=total_length, desc=file_name) as raw:
                        with open(save_path, "wb") as fp:
                            shutil.copyfileobj(raw, fp)
            except Exception as e:
                print(f" {file_name} fail：{e}")
                if os.path.exists(save_path):
                    os.remove(save_path)
                raise
        else:
            print(f"skip {file_name} exsiet")

    total_file = os.path.join(download_path, 'total.tar')
    if not os.path.exists(total_file):
        print("merge")
        with open(total_file, 'wb') as fp:
            for f_path in tqdm(split_files, desc="prob"):
                with open(f_path, 'rb') as read:
                    fp.write(read.read())
        print("fine")
    else:
        print(f"skip total.tar exist")

    print("delete")
    for f_path in split_files:
        if os.path.exists(f_path):
            os.remove(f_path)
    print("fine")

    return total_file


def download_annotations(download_save_path, download_url):
    os.makedirs(download_save_path, exist_ok=True)  # 确保标注下载目录存在
    anno_path = os.path.join(download_save_path, 'annotations.zip')

    if not os.path.exists(anno_path):
        print("download annotations.zip...")
        with requests.get(download_url, stream=True, verify=False) as r:
            total_length = int(r.headers.get("Content-Length", 0))
            with tqdm.wrapattr(r.raw, "read", total=total_length, desc="标注文件下载") as raw:
                with open(anno_path, "wb") as out:
                    shutil.copyfileobj(raw, out)
        print("fine")
    else:
        print(f"skip annotations.zip exist")

    return anno_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='data/PoseTrack21')
    parser.add_argument('--download_url', type=str,
                        default='https://github.com/anDoer/PoseTrack21/releases/download/v0.1/posetrack21_annotations.zip')
    parser.add_argument('--video_source_url', type=str, default='https://posetrack.net/posetrack18-data/')
    parser.add_argument('--token', type=str, required=True)
    parser.add_argument('--encoding', type=str, default='utf-8', help='Token编码方式（utf-8/latin-1）')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    save_path = args.save_path
    os.makedirs(save_path, exist_ok=True)

    video_extract_flag = os.path.join(save_path, 'posetrack18_images')  
    anno_extract_flag = os.path.join(save_path, 'PoseTrack21/posetrack_person_search/train.json')  # 标注解压后的核心文件

    if not os.path.exists(video_extract_flag):
        download_path = 'Videos'
        archive_path = download_posetrack_videos(download_path, video_source_url=args.video_source_url)

        print("unzip...")
        with tarfile.open(archive_path) as archive_fp:
            def is_within_directory(directory, target):
                abs_directory = os.path.abspath(directory)
                abs_target = os.path.abspath(target)
                prefix = os.path.commonprefix([abs_directory, abs_target])
                return prefix == abs_directory


            def safe_extract(tar, path=".", members=None, *, numeric_owner=False):
                for member in tar.getmembers():
                    member_path = os.path.join(path, member.name)
                    if not is_within_directory(path, member_path):
                        raise Exception("fail")
                tar.extractall(path, members, numeric_owner=numeric_owner, filter='data') 


            safe_extract(archive_fp, save_path)
        print("fine")
    else:
        print(f"skip {video_extract_flag}")

    if not os.path.exists(anno_extract_flag):
        annotation_path = download_annotations(download_path, args.download_url)

        print("unzip...")
        try:
            with zipfile.ZipFile(annotation_path, 'r') as zip_fp:
                zip_fp.extractall(save_path, pwd=bytes(args.token, args.encoding))
            print("fine")
        except RuntimeError as e:
            if "Bad password" in str(e):
                print(f"fail:{args.encoding}")
            raise
    else:
        print(f"skip{anno_extract_flag}")

    print("fine")
