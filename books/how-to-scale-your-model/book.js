/* Austin et al., How to Scale Your Model: A Systems View of LLMs on TPUs (Google DeepMind, 2025):
 * the pages of this companion, in book order.
 * [id, file, short label, title, built?]  A page with built === false is listed without a link. */
window.BOOK = {
  id: 'how-to-scale-your-model',
  short: 'Scaling TPUs',
  title: 'How to Scale Your Model: A Systems View of LLMs on TPUs',
  home: 'index.html',
  captionMarkdown: true,   // scene captions use `code` and **bold**: the engine renders them
  pages: [
    ['ch01', 'ch01.html', 'Ch 1', 'Introduction and rooflines', true],
    ['ch02', 'ch02.html', 'Ch 2', 'All about TPUs', true],
    ['ch03', 'ch03.html', 'Ch 3', 'Sharded matrices and how to multiply them', true],
    ['ch04', 'ch04.html', 'Ch 4', 'Transformers', true],
    ['ch05', 'ch05.html', 'Ch 5', 'Training', true],
    ['ch06', 'ch06.html', 'Ch 6', 'Training LLaMA 3 on TPUs', true],
    ['ch07', 'ch07.html', 'Ch 7', 'All about Transformer inference', true],
    ['ch08', 'ch08.html', 'Ch 8', 'Serving LLaMA 3-70B on TPUs', true],
    ['ch09', 'ch09.html', 'Ch 9', 'Profiling', true],
    ['ch10', 'ch10.html', 'Ch 10', 'Programming TPUs in JAX', true],
  ],
};
