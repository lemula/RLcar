# 赛道 XY 坐标

横向跟踪场景 4 为自定义双内凹闭环，场景 5、6、7 分别读取本目录的雪邦、罗德里格斯兄弟、加泰罗尼亚赛道中心线。生成轨迹时使用 SciPy 周期三次样条按弧长重采样，并将起点和航向对齐到仿真坐标系的 (0, 0) 和 +X 方向。下列 CSV 和 PNG 保留原始坐标轴方向。

三张 PNG 按附件顺序排列。CSV 采用米制局部坐标，保留 TUMFTM 源数据的轴向与点序，将每条赛道的首个样本平移至 (0, 0)。X 向右，Y 向上，图中两轴等比例。

x_m、y_m 为中心线平面坐标，s_m 为沿中心线累计距离。源点平均间隔约 5 m。每份 CSV 最后一行重复首点坐标以闭合一圈，s_m 记录整圈长度。保留三位小数用于数据交换。

| 附件 | 赛道 | 公布圈长（m） | CSV 中心线圈长（m） | 独立点数 |
| --- | --- | ---: | ---: | ---: |
| 1 | 雪邦国际赛道 | 5543 | 5537.4 | 1108 |
| 2 | 罗德里格斯兄弟赛道 | 4304 | 4297.2 | 860 |
| 3 | 巴塞罗那－加泰罗尼亚赛道 | 4655 | 4649.8 | 931 |

中心线采用 TUMFTM 基于 OpenStreetMap 整理和平滑的数据。灰色路面范围由数据库提供的左右估计宽度生成。公布圈长与数据库的平面折线圈长有小幅差异，CSV 保留源数据的米制尺度。

第 3 张图采用 2007–2020 年 F1 布局，包含旧 10 号弯和末段减速弯。a–f 为截图橙色标记配准后在数据库中心线上的近似位置。图中的蓝线为数据库中心线。

| 原图标记 | X（m） | Y（m） |
| --- | ---: | ---: |
| a | -180 | 110 |
| b | -51 | 375 |
| c | -170 | -264 |
| d | -797 | -702 |
| e | -670 | -572 |
| f | -463 | -32 |

## 数据出处

- [TUMFTM Racetrack Database](https://github.com/TUMFTM/racetrack-database/tree/e59595d1f3573b30d1ded6a08984935b957688e0)
- [Sepang.csv](https://github.com/TUMFTM/racetrack-database/blob/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/Sepang.csv)，原始文件 SHA-256 为 89ee026fd439e9b41311fc742b44efb120c3c1148f55e5963b38b62971352eaf。
- [MexicoCity.csv](https://github.com/TUMFTM/racetrack-database/blob/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/MexicoCity.csv)，原始文件 SHA-256 为 fc16f83e3e81308a47b8726439f0ff3bb7ce7593f0fdcea053d61e47a14c89f3。
- [Catalunya.csv](https://github.com/TUMFTM/racetrack-database/blob/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/Catalunya.csv)，原始文件 SHA-256 为 8d6dc9d50e98bdecd818cb880a4b12bb5cec25d699a6b774e0b593c0f8a9da5e。
- [TUMFTM 数据库许可](https://github.com/TUMFTM/racetrack-database/blob/e59595d1f3573b30d1ded6a08984935b957688e0/LICENSE) · [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)
- [雪邦公布圈长](https://www.formula1.com/en/latest/article/vital-statistics-the-malaysian-grand-prix.7KJRxZH1EAYZJAdPUZBEz.7KJRxZH1EAYZJAdPUZBEz) · [墨西哥城公布圈长](https://www.formula1.com/en/information/mexico-autodromo-hermanos-rodriguez-mexico-city.1K2WPfBcI8kTXjcTHcbsBM) · [巴塞罗那旧布局公布圈长](https://www.circuitcat.com/wp-content/uploads/2020/07/BriefingNotes_v2.pdf#page=3)
- [巴塞罗那 2021 年 10 号弯改线](https://www.circuitcat.com/en/news/circuit/fia-and-fim-give-the-go-ahead-to-the-changes-made-on-the-circuits-track/) · [巴塞罗那 2023 年 F1 末段改线](https://www.formula1.com/en/latest/article/circuit-de-barcelona-catalunya-to-feature-new-configuration-for-2023-spanish.6ZQgemg7eOlAJbBtu56PHE.6ZQgemg7eOlAJbBtu56PHE)
