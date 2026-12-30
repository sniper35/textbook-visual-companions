/* Allal et al., The Smol Training Playbook (Hugging Face, Oct 2025): the pages of this companion, in book order.
 * [id, file, short label, title, built?]  A page with built === false is listed without a link. */
window.BOOK = {
  id: 'smol-training-playbook',
  short: 'Smol Playbook',
  title: 'The Smol Training Playbook: The Secrets to Building World-Class LLMs',
  home: 'index.html',
  captionMarkdown: true,   // scene captions use `code` and **bold**: the engine renders them
  pages: [
    ['ch01', 'ch01.html', 'Ch 1', 'Training Compass and Ablation Discipline', true],
    ['ch02', 'ch02.html', 'Ch 2', 'Dense Architecture: Attention, Position and Stability', true],
    ['ch03', 'ch03.html', 'Ch 3', 'Sparse MoE, Hybrid Models and Tokenizers', true],
    ['ch04', 'ch04.html', 'Ch 4', 'Optimisers, Learning Rate Schedules and Scaling Laws', true],
    ['ch05', 'ch05.html', 'Ch 5', 'Data Curation, the Training Marathon and Mid-Training', true],
    ['ch06', 'ch06.html', 'Ch 6', 'Post-Training Compass, Evaluations and SFT Foundations', true],
    ['ch07', 'ch07.html', 'Ch 7', 'SFT Capabilities, Hyperparameters and Reasoning Mid-Training', true],
    ['ch08', 'ch08.html', 'Ch 8', 'Preference Optimisation and On-Policy RL (DPO, APO and RLVR)', true],
    ['ch09', 'ch09.html', 'Ch 9', 'GPU Architecture, Roofline and Interconnects', true],
    ['ch10', 'ch10.html', 'Ch 10', 'Storage, Cluster Resilience and Parallelism Sizing', true],
  ],
};
