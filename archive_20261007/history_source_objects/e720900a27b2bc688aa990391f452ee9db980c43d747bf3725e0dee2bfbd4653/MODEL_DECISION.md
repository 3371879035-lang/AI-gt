# 诊断选择与来源审计

我选择已有E215作为唯一推荐票，理由是它来自强父模型、实际合法full-refit与完整源码链，能与已提交E217在精确相同Iron下比较Time排序。没有用负于父模型数分钟的冷模型作为官方诊断，也没有生成预测扰动来探测隐藏答案。

E235最强已知官方96.5136的包及CSV哈希与档案完全一致。固定部署为SAM、13专家、11epochs，原inner1/16/11中位数，完整训练2754行；此前训练顺序确认存在负结果，不能以官方小增益抹掉该不稳定性。E217官方96.5084同样精确绑定。二者共享答案哈希不代表预测相同；实测CSV Time列哈希不同。

核验两个kit全部artifact manifest的源和参数文件字节，未反序列化模型、未读取官方训练/测试数据、未解码标签、未生成或修改CSV。源码审计包含实际export/inference入口、部署范围、冻结选择、三个原dev结果、full-refit报告。更多kit中的DEPLOYMENT_FREEZE.json是复制的E235遗留文件，不能当作E215证据；E215/E217真实绑定使用MORE_DEPLOYMENT_FREEZE.json、MORE_ARTIFACT_MANIFEST.json及各自FULL_REFIT报告。

旧01_T2W07b_TrainCal_Rebuilt的已提交包哈希7a73bd...、CSV be4d3d...、官方用户记录96.513已经存在；不是一个可当新信息重投的控制包。现有官方档案E215列为未测试，但平台未独立查询，提交前应核用户实际历史，避免同内容重复。

此单票不是完美机制因果实验。37vs1epoch阻止把 E215/E217区别全部归于members/pooled objective。目标明确缩小到“已有部署recipe的局部排序是否转移”，结果意义和限制预先冻结于TICKET_PROTOCOL.md。若root希望严格sameclock loss识别，应另起受审部署协议而不是偷改此包；本分析不训练、不改预测，不扩大提交数量。
