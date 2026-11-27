# Harmony 补丁示例

[English](notable_examples.md) | 简体中文

初学 Harmony 时，有些补丁不容易写对。下面按使用场景列出示例；点击小节标题即可查看对应的源码。

## [最简单的方法补丁](https://github.com/toasterparty/oc2-modding/blob/58efd3ab97668fd8047bf3ad79c129374bfb624a/OC2Modding/CustomOrderLifetime.cs#L26-L31)

如果目标方法可以像示例中这样直接指定，就优先采用这种写法。

## [为子类和私有方法打补丁](https://github.com/toasterparty/oc2-modding/blob/55dc329ebfd0d89b3352235c85f24e8daf855512/OC2Modding/DisplayModsOnResultsScreen.cs#L144-L149)

示例展示了如何为子类的方法打补丁。如果目标是私有方法，可以用引号把方法名写成字符串来指定它。

有时还需要在文件顶部添加 `using` 指令，引入目标类所在的命名空间。在 dnSpy 中，命名空间以金色文字显示。

## [用一个补丁处理多个方法](https://github.com/toasterparty/oc2-modding/blob/55dc329ebfd0d89b3352235c85f24e8daf855512/idea/DisplayLeaderboardScores.cs#L239-L254)

如果多个方法需要相同的补丁逻辑，可以使用 `AccessTools` 批量指定目标方法。

## [读写类的私有数据](https://github.com/toasterparty/oc2-modding/blob/9c748c8453682b6b2e120802755ca7a9705587eb/OC2Modding/LevelProgression.cs#L106-L119)

在类的外部编写补丁时，通常只能直接访问公开的数据。示例展示了如何通过反射读写私有字段。

## [为有多个重载的方法打补丁](https://github.com/toasterparty/oc2-modding/blob/7d284ff5db821f27cd5ee3e0868e744629405539/OC2Modding/Nerfs.cs#L269)

如果多个方法同名，可以在声明补丁时指定参数类型，明确要匹配哪一个重载。

## [调用私有方法](https://github.com/toasterparty/oc2-modding/blob/9eb4eab953be71ab5da4f2e17ecda37a136c26af/OC2Modding/ArchipelagoClient/ArchipelagoLoginGUI.cs#L36-L37)

补丁代码位于原类之外，默认不能直接调用类的私有方法（`private`）或受保护方法（`protected`）。示例展示了如何通过反射调用这类方法。

## [替换 IL 指令](https://github.com/toasterparty/oc2-modding/blob/b49a5c5d2957bba2b86a9c161b57de7d778ae294/OC2Modding/OC2ModdingConfiguration.cs#L989-L1031)

有时需要直接修改方法的中间语言（IL）指令。这个示例只展示了这类操作的一种用法。
