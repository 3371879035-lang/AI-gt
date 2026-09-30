离线模型推理套件
命令：D:\python\python.exe -X utf8 -B run.py 官方测试CSV所在目录
输入目录只需 test_samples.csv、test_features.csv，不得含测试标签。
输出 packages/ 下五份 result.csv 与结果ZIP。
本套件使用实际神经网络参数、预处理参数及T2祖先模型，不读取冻结测试预测数组。
第一份的校正量来自训练期折外预测；不使用整批测试预测统计量。
重建模型不是原始DeepSeek预测数组的字节副本，原始候选哈希不可沿用。
只有本机离线复现证据，未取得官方新评分或资格认定。
