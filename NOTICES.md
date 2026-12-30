# Notices

## Books

Each companion explains one of these works in its own words, pictures and experiments, and adds newer material. It quotes or closely follows the original in places, such as exercise statements, definitions and pseudocode. Those parts remain under the licence of the original work. Changes and mistakes are ours, not the authors'.

| Companion | Original work | Licence of the original |
|---|---|---|
| [`axler-ladr`](books/axler-ladr/) | [Sheldon Axler, Linear Algebra Done Right, 4th ed. (Springer, 2024)](https://linear.axler.net/) | CC BY-NC 4.0 |
| [`rigollet-hds`](books/rigollet-hds/) | [Philippe Rigollet, 18.S997 High-Dimensional Statistics, lecture notes (MIT OpenCourseWare, Spring 2015)](https://ocw.mit.edu/courses/18-s997-high-dimensional-statistics-spring-2015/) | CC BY-NC-SA 4.0 |
| [`xiao-zhu-foundations-llm`](books/xiao-zhu-foundations-llm/) | [Tong Xiao and Jingbo Zhu, Foundations of Large Language Models (arXiv:2501.09223v2, 2025)](https://arxiv.org/abs/2501.09223) | CC BY-NC 4.0 |
| [`lambert-rlhf`](books/lambert-rlhf/) | [Nathan Lambert, Reinforcement Learning from Human Feedback (web edition, November 2026)](https://rlhfbook.com/) | CC BY-NC-SA 4.0 (chapters), MIT (code) |
| [`smol-training-playbook`](books/smol-training-playbook/) | [Loubna Ben Allal et al., The Smol Training Playbook (Hugging Face, 2025)](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | CC BY 4.0 |
| [`murphy-rl-overview`](books/murphy-rl-overview/) | [Kevin P. Murphy, Reinforcement Learning: An Overview (arXiv:2412.05265v5, 2025)](https://arxiv.org/abs/2412.05265) | CC BY 4.0 |
| [`how-to-scale-your-model`](books/how-to-scale-your-model/) | [Jacob Austin et al., How to Scale Your Model (Google DeepMind, 2025)](https://github.com/jax-ml/scaling-book) | MIT |
| [`ultra-scale-playbook`](books/ultra-scale-playbook/) | [Nouamane Tazi et al., The Ultra-Scale Playbook: Training LLMs on GPU Clusters (Hugging Face, 2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Apache-2.0 |

Licences were read at each work's own source on 29 December 2026. If you are an author or publisher and want something corrected or removed, please open an issue: see [CONTRIBUTING.md](CONTRIBUTING.md).

Licence texts in `LICENSES/`: `CC-BY-NC-SA-4.0.txt`, `Apache-2.0.txt` (The Ultra-Scale Playbook) and `MIT-scaling-book.txt` (How to Scale Your Model). The others are at <https://creativecommons.org/licenses/>.

## Fonts

`engine/fonts.js` and `engine/companion.css` embed parts of Inter, JetBrains Mono and STIX Two Text. All three are under the SIL Open Font License 1.1: `LICENSES/OFL-inter.txt`, `LICENSES/OFL-jetbrainsmono.txt` and `LICENSES/OFL-stixtwotext.txt`. The pages also request the same fonts from Google Fonts.

## Datasets and model output

Scripts download datasets when they run. Some saved results in `data/` and `assets/` contain short excerpts of them, or text that a language model generated from them.

| Dataset | Used by | Licence |
|---|---|---|
| GSM8K (OpenAI) | `lambert-rlhf`, `xiao-zhu-foundations-llm` | MIT |
| MMLU | `lambert-rlhf` | MIT |
| UltraFeedback | `lambert-rlhf` | MIT |
| No Robots (Hugging Face) | `lambert-rlhf` | CC BY-NC 4.0 |
| WikiText-2 | `lambert-rlhf` | CC BY-SA 3.0 and GFDL |
| TweetEval | `xiao-zhu-foundations-llm` | not stated by the source; the tweets were removed from the saved results, only scores remain |
| ZIP code digits and NCI60, from *The Elements of Statistical Learning* | `rigollet-hds` | not stated by the source; downloaded by the script |
