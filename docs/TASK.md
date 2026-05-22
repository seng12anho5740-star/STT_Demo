# STT Core 管线修复任务

## 问题清单 (按优先级)

1. 🔴 WhisperTranscriber 缺少关键推理参数 (beam_size, temperature等)
2. 🔴 AudioLoader._load_wav 缺少强制 16kHz 重采样
3. 🟡 AudioPreprocessor 缺少 VAD/静音裁剪
4. 🟡 交互模式跳过了完整管线 (缺 normalize/format)
5. 🔴 区段缺失/金鱼记忆 Bug (需排查)

## 修复顺序
- [ ] 1. WhisperTranscriber 参数修复
- [ ] 2. AudioLoader 重采样修复
- [ ] 3. AudioPreprocessor 增强 (VAD)
- [ ] 4. 交互模式管线修复
- [ ] 5. 区段缺失 Bug 排查修复
