<h1 align="center">MuScleLoRA</h1>

<h3 align="center">
  Acquiring Clean Language Models from Backdoor Poisoned Datasets<br>
  by Downscaling Frequency Space
</h3>

<p align="center">
  <a href="https://aclanthology.org/2024.acl-long.441/"><img src="https://img.shields.io/badge/ACL_2024-Paper-2563eb" alt="ACL 2024 Paper"></a>
  <a href="https://arxiv.org/abs/2402.12026"><img src="https://img.shields.io/badge/arXiv-2402.12026-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="#-citation"><img src="https://img.shields.io/badge/Citation-BibTeX-orange?logo=googlescholar&amp;logoColor=white" alt="Citation"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-black" alt="GPL-3.0 License"></a>
</p>

<p align="center">
  <img src="./MuScleLoRA.png" alt="Overview of MuScleLoRA" width="95%">
</p>

## 🔧 Dependencies

MuScleLoRA builds on [OpenBackdoor](https://github.com/thunlp/OpenBackdoor). Install the dependencies from the repository root.

```bash
pip3 install -r requirements.txt
```

If pip cannot install `opendelta`, install it from [OpenDelta](https://github.com/thunlp/OpenDelta). For full-parameter LLM training without a defense, install `deepspeed` to reduce GPU memory use.

[StyleBkd](https://doi.org/10.18653/v1/2021.emnlp-main.374) requires the corresponding `lievan/[style]` GPT-2 weights from [Hugging Face](https://huggingface.co/lievan).

## 🚀 Running the experiments

Run the scripts from the repository root. Create the log directories before running the scripts.

```bash
mkdir -p llmLogs plmLogs baselineLogs frequencyLogs
```

The scripts run attacks from `start` (inclusive) to `end` (exclusive). For example, `0 1` runs only BadNets and `0 4` selects all four attacks.

| Index | Attack |
| --- | --- |
| 0 | [BadNets](https://doi.org/10.18653/v1/2020.acl-main.249) |
| 1 | [AddSent](https://doi.org/10.1109/ACCESS.2019.2941376) |
| 2 | [StyleBkd](https://doi.org/10.18653/v1/2021.emnlp-main.374) |
| 3 | [HiddenKiller](https://doi.org/10.18653/v1/2021.acl-long.37) |

In the `way` argument, `vanilla` runs without a defense, `ga` enables gradient alignment, and `mslr` enables multiple radial scalings. Other options include [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9), [Prefix-Tuning](https://doi.org/10.18653/v1/2021.acl-long.353), and [adapters](https://proceedings.mlr.press/v97/houlsby19a.html). The available combinations depend on the script.

### LLM experiments

Run `python llmDefense.py --config_path <path-to-config>` or use the shell script below.

```bash
bash llm.sh \
    [dataset:sst-2/hsol/lingspam/agnews/miniagnews] \
    [modelname:llama/gpt] \
    [way:vanilla/mslr/lora/ga+lora/ga+lora+mslr/prefix] \
    [start:0-3] \
    [end:1-4] \
    [notation]
```

### PLM experiments

Run `python plmDefense.py --config_path <path-to-config>` or use the shell script below.

```bash
bash plm.sh \
    [dataset:sst-2/hsol/lingspam/agnews/miniagnews] \
    [modelname:bert-large/roberta-large/bert/roberta] \
    [way:vanilla/ga/mslr/lora/ga+lora/ga+lora+mslr/adapter/prefix] \
    [start:0-3] \
    [end:1-4] \
    [poison_rate:0-1] \
    [notation]
```

### End-to-end baselines

Run `python e2ebaselineDefense.py --config_path <path-to-config>` or use the shell script below.

```bash
bash e2ebaseline.sh \
    [dataset:sst-2/hsol/lingspam/agnews/miniagnews] \
    [modelname:bert/roberta/bert-large/roberta-large/llama] \
    [defender:onion/bki/cube/strip/rap/onionllm/stripllm] \
    [start:0-3] \
    [end:1-4]
```

For the LLM configurations of ONION and STRIP, set the `defender` argument to `onionllm` or `stripllm`.

### Fourier analyses

The shell script selects a configuration from [frequencyConfigs/](./frequencyConfigs/) and passes it to [fourierAnalysis.py](./fourierAnalysis.py).

```bash
bash fourierAnalysis.sh \
    [dataset:sst-2/hsol/lingspam/agnews/miniagnews] \
    [modelname:bert/roberta/bert-large/roberta-large/llama] \
    [way:vanilla/mslr/lora/ga+lora/ga+lora+mslr] \
    [start:0-3] \
    [end:1-4] \
    [poison_rate:0-1] \
    [notation]
```

## 🙏 Acknowledgements

This work builds on the following projects.

- OpenBackdoor: [https://github.com/thunlp/OpenBackdoor](https://github.com/thunlp/OpenBackdoor)
- OpenDelta: [https://github.com/thunlp/OpenDelta](https://github.com/thunlp/OpenDelta)
- PEFT: [https://github.com/huggingface/peft](https://github.com/huggingface/peft)

## 📝 Citation

```bibtex
@inproceedings{wu2024acquiring,
  title   = {Acquiring Clean Language Models from Backdoor Poisoned Datasets by Downscaling Frequency Space},
  author  = {Wu, Zongru and Zhang, Zhuosheng and Cheng, Pengzhou and Liu, Gongshen},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year    = {2024},
  address = {Bangkok, Thailand},
  pages = {8116--8134},
  doi = {10.18653/v1/2024.acl-long.441}
}
```
