/* Tazi, Mom, Zhao, Nguyen, Mekkouri, von Werra & Wolf, The Ultra-Scale Playbook: Training LLMs on GPU Clusters (Hugging Face, 2025).
 * [id, file, short label, title, built?]  A page with built === false is listed without a link. */
window.BOOK = {
  id: 'ultra-scale-playbook',
  short: 'Ultra-Scale',
  title: 'The Ultra-Scale Playbook: Training LLMs on GPU Clusters',
  home: 'index.html',
  captionMarkdown: true,   // scene captions use `code` and **bold**: the engine renders them
  pages: [
    ['ch01', 'ch01.html', 'Ch 1', 'Single-GPU memory, activation recomputation, and gradient accumulation', true],
    ['ch02', 'ch02.html', 'Ch 2', 'Data parallelism and ZeRO (Stages 1–3 / FSDP)', true],
    ['ch03', 'ch03.html', 'Ch 3', 'Tensor parallelism and sequence parallelism', true],
    ['ch04', 'ch04.html', 'Ch 4', 'Context parallelism and Ring Attention', true],
    ['ch05', 'ch05.html', 'Ch 5', 'Pipeline parallelism: AFAB, 1F1B, interleaving, and DualPipe', true],
    ['ch06', 'ch06.html', 'Ch 6', 'Expert parallelism, 5D parallelism synthesis, and cluster benchmarking', true],
    ['ch07', 'ch07.html', 'Ch 7', 'GPU architecture, kernel fusion, and FlashAttention 1–3', true],
    ['ch08', 'ch08.html', 'Ch 8', 'Mixed precision training: FP16, BF16, and FP8 pretraining', true],
    ['appA', 'appA.html', 'App A', 'Appendices A0–A3: collectives, profiling, LLM scales, and overlap math', true],
  ],
};
