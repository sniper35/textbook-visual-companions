# Textbook visual companions

Interactive study companions for 8 openly licensed books and long-form guides on linear algebra, statistics, language models and large-scale training. Each chapter is one web page: the ideas are animations you can play, step and scrub, and the measured curves come from scripts in this repository.

![A companion page with one of its animated scenes](docs/preview.png)

**Read them online: <https://sniper35.github.io/textbook-visual-companions/>**

To read offline, clone the repository and open `index.html` in a browser. There is nothing to install and no server to run.

## What is here

| Book | Folder |
|---|---|
| Axler, *Linear Algebra Done Right* | `books/axler-ladr` |
| Rigollet, *High-Dimensional Statistics* | `books/rigollet-hds` |
| Xiao and Zhu, *Foundations of Large Language Models* | `books/xiao-zhu-foundations-llm` |
| Lambert, *Reinforcement Learning from Human Feedback* | `books/lambert-rlhf` |
| Murphy, *Reinforcement Learning: An Overview* | `books/murphy-rl-overview` |
| Hugging Face, *The Smol Training Playbook* | `books/smol-training-playbook` |
| Hugging Face, *The Ultra-Scale Playbook* | `books/ultra-scale-playbook` |
| Google DeepMind, *How to Scale Your Model* | `books/how-to-scale-your-model` |

That is 158 chapter and exercise pages. Exercise answers stay folded until you open them. The books themselves are not included: [NOTICES.md](NOTICES.md) links to each one, and all of them are free to read online.

Inside a book's folder:

- `chNN.html` is a page, and `assets/` holds its animations and figures.
- `code/` holds the listings shown on the pages, as files you can run.
- `checks/` holds the scripts that produce or verify the numbers, and `data/` their saved results.

`engine/` is the shared animation engine, in plain JavaScript with no dependencies.

## Run the checks

```sh
python3 tools/check.py             # listings, links and the site build
python3 tools/check.py --tests     # also the engine's tests: needs Node and Chrome
```

To rerun a book's own scripts, install [uv](https://docs.astral.sh/uv/), run `tools/setup_venv.sh`, then for example `.venv/bin/python books/axler-ladr/checks/ch01_all_checks.py`. Some scripts download public datasets or models. Scripts with `box` in their name ran on a Linux machine with RTX 5080 GPUs (16 GB each), and their results are saved in `data/`.

## How it was made

The pages were written with AI assistance (mostly Claude and Gemini) and checked by scripts and by separate AI review passes. They can still be wrong. If a page and the book disagree, trust the book and please [open an issue](CONTRIBUTING.md).

This is an independent project. It is not affiliated with or endorsed by the authors or publishers of the books, or by 3Blue1Brown, whose videos inspired the style of the animations.

## Licence

- **Code** (`engine/`, `tools/`, `tests/`, and each book's `code/`, `checks/` and `assets/`): [MIT](LICENSE).
- **Pages, their text and figures, and saved results**: [CC BY-NC-SA 4.0](LICENSES/CC-BY-NC-SA-4.0.txt). Several of the books only allow non-commercial use, so this does too.
- **Books, fonts and datasets** keep their own licences: see [NOTICES.md](NOTICES.md).
