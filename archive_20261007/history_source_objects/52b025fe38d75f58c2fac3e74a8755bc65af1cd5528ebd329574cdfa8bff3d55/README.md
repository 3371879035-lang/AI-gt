# 五个探索候选（按用户新要求整理）

现有四个冻结模型包，以及一个0.5*C063+0.5*C064的固定等权融合包。融合不重新训练、不拟合或扫描权重，也不以官方回执调整输出。五个CSV身份各不相同，均322行、只含result.csv、Iron保持原最高分父预测。不是五次新结构训练，也不保证官方超过96.513。

推荐顺序01到05。01两seed六开发fold微正，但历史确认负/零；02三重复开发fold分差均微正，未另做确认；其余效果更小。完整位置、哈希见INDEX.json。

- 01 C063_Bilinear：开发均值+0.000987699；CSV SHA256 a938b5f777d4ca0935a4296cb15d64257ba3a07fb93a5a59a25dfdfdd53f9f0c；ZIP位置 D:\AI+钢铁2\releases\recommended_five_20261001\01_C063_Bilinear\求放过_bf_tap_predict_round2.zip
- 02 C063xC064_EqualBlend：开发均值+0.000640068；CSV SHA256 4f4277bbd0d7e552f209233eb90538995a7c86acc8482479c6183d781f2ebaa1；ZIP位置 D:\AI+钢铁2\releases\recommended_five_20261001\02_C063xC064_EqualBlend\求放过_bf_tap_predict_round2.zip
- 03 C062_Attention：开发均值+0.000181604；CSV SHA256 cfa0550d0beb73d04da520149040c708ec15e57c7b6e2070bc3651f86c90e724；ZIP位置 D:\AI+钢铁2\releases\recommended_five_20261001\03_C062_Attention\求放过_bf_tap_predict_round2.zip
- 04 C064_AttentionPC：开发均值+0.000158759；CSV SHA256 a887ce765ed0640ad7a3ffbf70e7fc67e8f2f77dac8a721431f31436e19e6c08；ZIP位置 D:\AI+钢铁2\releases\recommended_five_20261001\04_C064_AttentionPC\求放过_bf_tap_predict_round2.zip
- 05 C093_TargetScoreTangent：开发均值+0.000049368；CSV SHA256 543bb9db14c508ec85fa7a9eb86ffa9cf0a2db595dbd03ab43bb952ddafb8735；ZIP位置 D:\AI+钢铁2\releases\recommended_five_20261001\05_C093_TargetScoreTangent\求放过_bf_tap_predict_round2.zip

提交时选择某一子文件夹里的求放过_bf_tap_predict_round2.zip；不要把整个合集目录或记录文件作为比赛结果上传。

原三个来源模型可从已有MODEL_REPRODUCTION独立推理，随后用本目录assemble_equal_blend.py组装02。其余两包各自来源模型/记录也保留在steel2_20261001_22中。新进程等权组装已核对CSV逐字节一致；完整来源模型的独立进程推理在上一轮已核验。

最新：已执行reproduce_blend_from_models.ps1，在独立进程重新从冻结模型推理C063/C064后组装02，CSV逐字节一致，不只是重复读取原CSV。
