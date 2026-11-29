# 椒盐噪声图像恢复与稀疏信号重构

以候选像素优化和稀疏正则化为核心的数值建模实训。[论文](Paper.md)

## 题目

1. 对 30% 和 50% 两档椒盐噪声，采用自适应中值滤波检测候选像素。固定其余像素，对候选像素的非光滑数据项作平滑化，并在灰度盒约束内用投影梯度求解。对照收敛迭代数、耗时、SNR、PSNR 等指标。
2. 在统一的候选像素模型内比较五种保边势函数，包括平方根型、幂函数、Log-cosh、Fair 和分段二次线性的 Huber 势。分析各势函数对恢复质量和边缘保持的影响。
3. 长度为 $2^{12}$ 的信号中有 160 个随机非零分量，取值为 $\pm1$。建立 $\ell_1$ 正则化重构问题，对非光滑项作平滑化，用修正 PRP 共轭梯度法求解，并与 GPSR 投影方法比较。

## 数据

第一、二问提供题目附带的 [17 张测试图像](Data/standard-test-images/)。输入也可用自己的含噪图像，或用固定随机种子对干净输入合成椒盐噪声。图库来源见 [第三方资料](ThirdParty.md)。

第三问的数据由随机种子和 [稀疏实例配置](Data/sparse-instance.yaml) 生成，指定信号维数、测量维数、非零数、测量噪声和正则系数比例。

[实训数值结果](Results/) 含噪声检测、图像恢复质量、势函数对比与稀疏信号重构汇总。

## 运行

在仓库根目录使用 Python 3.10 或 3.11。示例为题目附件中的干净图像添加噪声后恢复。

~~~bash
python -m pip install -r Code/requirements.txt
python Code/q1.py Data/standard-test-images/cameraman.tif outputs/q1.png --noise 0.3 --corrupt
python Code/q2.py Data/standard-test-images/cameraman.tif outputs/q2.png --noise 0.5 --corrupt --potential fair
python Code/q3.py --seed 1000
python Code/q3.py --seed 1000 --method gpsr --output outputs/q3-gpsr.csv
~~~

`q1.py --edge-only` 使用纯保边目标。`q2.py --help` 可查看各势函数及参数。第三问以同一个种子运行 PRP 和 GPSR，可得到相同实例的两组重构结果。

## 贡献者

[@Soren-ABT](https://github.com/Soren-ABT)

## 许可

本仓库的原创内容采用 [GNU Affero General Public License v3.0](LICENSE)（`AGPL-3.0-only`）。题目材料、题给数据、评述及其他第三方材料的使用条件以各自来源为准。
