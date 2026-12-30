/* Murphy, Reinforcement Learning: An Overview (arXiv 2412.05265v5, Dec 2025): the pages of this companion, in book order.
 * [id, file, short label, title, built?]  A page with built === false is listed without a link. */
window.BOOK = {
  id: 'murphy-rl-overview',
  short: 'Murphy RL',
  title: 'Reinforcement Learning: An Overview',
  home: 'index.html',
  captionMarkdown: true,   // scene captions use `code` and **bold**: the engine renders them
  pages: [
    ['ch01', 'ch01.html', 'Ch 1', 'Sequential Decision Making and What RL Is', true],
    ['ch02a', 'ch02a.html', 'Ch 2a', 'Value Functions, Planning and TD Learning', true],
    ['ch02b', 'ch02b.html', 'Ch 2b', 'SARSA, Q-learning and Deep Q-Networks', true],
    ['ch03a', 'ch03a.html', 'Ch 3a', 'Policy Gradients and Actor-Critic', true],
    ['ch03b', 'ch03b.html', 'Ch 3b', 'Policy Improvement: TRPO, PPO and Off-Policy Methods', true],
    ['ch03c', 'ch03c.html', 'Ch 3c', 'RL as Inference', true],
    ['ch04a', 'ch04a.html', 'Ch 4a', 'Model-Based RL: Planning with a Model', true],
    ['ch04b', 'ch04b.html', 'Ch 4b', 'World Models and Predictive Representations', true],
    ['ch05a', 'ch05a.html', 'Ch 5a', 'Games and Solution Concepts', true],
    ['ch05b', 'ch05b.html', 'Ch 5b', 'Multi-Agent RL Algorithms', true],
    ['ch06a', 'ch06a.html', 'Ch 6a', 'RL for LLMs', true],
    ['ch06b', 'ch06b.html', 'Ch 6b', 'LLMs for RL, and an Implementation', true],
    ['ch07a', 'ch07a.html', 'Ch 7a', 'Exploration, Distributional RL and Intrinsic Motivation', true],
    ['ch07b', 'ch07b.html', 'Ch 7b', 'Hierarchy, Imitation, Offline RL and General RL', true],
  ],
};
