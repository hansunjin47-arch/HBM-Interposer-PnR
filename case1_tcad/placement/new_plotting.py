from new_setting import *
from collections import defaultdict
import matplotlib.pyplot as plt

version_name = '1_1'

base_df = pd.read_csv('./InputFiles/base_die_bump_250306.csv')
pkg_df = pd.read_csv('./InputFiles/pkg_bump_250306.csv')
result_df = pd.read_csv(f'./new_result_data_s3_ver{version_name}.csv')

groups = ['group1', 'group2', 'group3', 'group4', 'group5']
color_list = ["red", "blue", "orange", "purple", "turquoise"]

# 그룹별 거리 기록용 딕셔너리
group_lengths = defaultdict(list)

for _, row in result_df.iterrows():
    dx = abs(row["via2_x"] - row["tsv_x"])
    dy = abs(row["via2_y"] - row["tsv_y"])

    dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)
    
    group = row["group"]
    group_lengths[group].append(dist)

# 통계 출력
print("=== base to via2 그룹별 직선 길이 통계 ===")
for group in groups:
    dists = group_lengths[group]
    if dists:
        print(f"{group}: min = {min(dists):.2f}, max = {max(dists):.2f}, mean = {np.mean(dists):.2f}")
    else:
        print(f"{group}: 데이터 없음")

def radius_to_s(r: float) -> float:
    # 주어진 반지름 r(pt 단위)에 해당하는 scatter plot의 s 값 (면적 pt² 단위)을 반환
    return math.pi * (r ** 2)/50

### base to via2 ###
# 그래프 그리기
fig, ax = plt.subplots(figsize=(30, 20))

subset = result_df[result_df["group"].isin(groups)]
for _, row in subset.iterrows():
    plt.plot([row["tsv_x"], row["via2_x"]], [row["tsv_y"], row["via2_y"]], color='dimgray', linewidth=0.5, zorder=2)

plt.scatter(pkg_df["bump_x"], pkg_df["bump_y"], color="lightgray", edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=1)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["via2_x"], subset["via2_y"], color=color_list[i], edgecolors="darkgray", linewidths=1, s=radius_to_s(10), marker='o', zorder=3, alpha=0.5)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["tsv_x"], subset["tsv_y"], label=group, color=color_list[i], edgecolors="darkgray", linewidths=0.5, s=radius_to_s(12.5), marker='o', zorder=4)

# 라벨 설정
plt.title("BASE to VIA2")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
ax.set_aspect('equal')

# 그래프 표시
plt.savefig(f"./Plotting/BASE to VIA2_ver{version_name}_.png")



# 그룹별 거리 기록용 딕셔너리
group_lengths = defaultdict(list)

for _, row in result_df.iterrows():
    dx = abs(row["via2_x"] - row["bump_x_post"])
    dy = abs(row["via2_y"] - row["bump_y_post"])

    dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)
    
    group = row["group"]
    group_lengths[group].append(dist)

# 통계 출력
print("=== via2 to pkg 그룹별 직선 길이 통계 ===")
for group in groups:
    dists = group_lengths[group]
    if dists:
        print(f"{group}: min = {min(dists):.2f}, max = {max(dists):.2f}, mean = {np.mean(dists):.2f}")
    else:
        print(f"{group}: 데이터 없음")

# 그룹별 거리 기록용 딕셔너리
group_lengths = defaultdict(list)

for _, row in result_df.iterrows():
    dx = abs(row["via2_x"] - row["tsv_x"])
    dy = abs(row["via2_y"] - row["tsv_y"])

    dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)

    dx = abs(row["bump_x_post"] - row["via2_x"])
    dy = abs(row["bump_y_post"] - row["via2_y"])

    dist += max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)
    
    group = row["group"]
    group_lengths[group].append(dist)

# 통계 출력
print("=== base to via2 to pkg 그룹별 직선 길이 통계 ===")
for group in groups:
    dists = group_lengths[group]
    if dists:
        print(f"{group}: min = {min(dists):.2f}, max = {max(dists):.2f}, mean = {np.mean(dists):.2f}")
    else:
        print(f"{group}: 데이터 없음")

### via2 to pkg ###
# 그래프 그리기
fig, ax = plt.subplots(figsize=(30, 20))

subset = result_df[result_df["group"].isin(groups)]
for _, row in subset.iterrows():
    plt.plot([row["via2_x"], row["bump_x_post"]], [row["via2_y"],  row["bump_y_post"]], color='dimgray', linewidth=0.5, zorder=2)

plt.scatter(pkg_df["bump_x"], pkg_df["bump_y"], color="lightgray", edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=1)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["bump_x_post"], subset["bump_y_post"], color=color_list[i], edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=3, alpha=0.5)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["via2_x"], subset["via2_y"], label=group, color=color_list[i], edgecolors="darkgray", linewidths=0.5, s=radius_to_s(10), marker='o', zorder=4)

# 라벨 설정
plt.title("VIA2 to PKG")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
ax.set_aspect('equal')

# 그래프 표시
plt.savefig(f"./Plotting/VIA2 to PKG_ver{version_name}.png")


### base to via2 to pkg ###
# 그래프 그리기
fig, ax = plt.subplots(figsize=(30, 20))

subset = result_df[result_df["group"].isin(groups)]
for _, row in subset.iterrows():
    plt.plot([row["tsv_x"], row["via2_x"]], [row["tsv_y"], row["via2_y"]], color='dimgray', linewidth=0.5, zorder=2)
for _, row in subset.iterrows():
    plt.plot([row["via2_x"], row["bump_x_post"]], [row["via2_y"],  row["bump_y_post"]], color='dimgray', linewidth=0.5, zorder=2)

plt.scatter(pkg_df["bump_x"], pkg_df["bump_y"], color="lightgray", edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=1)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["bump_x_post"], subset["bump_y_post"], color=color_list[i], edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=3, alpha=0.5)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["via2_x"], subset["via2_y"], color=color_list[i], edgecolors="darkgray", linewidths=0.5, s=radius_to_s(10), marker='o', zorder=4)

for i, group in enumerate(groups):
    subset = result_df[result_df["group"] == group]
    plt.scatter(subset["tsv_x"], subset["tsv_y"], label=group, color=color_list[i], edgecolors="darkgray", linewidths=0.5, s=radius_to_s(12.5), marker='o', zorder=4)

# 라벨 설정
plt.title("BASE to VIA2 to PKG")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
ax.set_aspect('equal')

# 그래프 표시
plt.savefig(f"./Plotting/BASE to VIA2 to PKG_ver{version_name}.png")