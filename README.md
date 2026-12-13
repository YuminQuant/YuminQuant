[![Yumin Wu, CQF — Quantitative research and engineering](assets/banner.svg)](https://yuminquant.github.io/)

[Website](https://yuminquant.github.io/) · [Research](https://yuminquant.github.io/writing/) · [Experience](https://yuminquant.github.io/experience.html) · [LinkedIn](https://www.linkedin.com/in/yumin-wu-a37198247/) · [Email](mailto:devinwym1022@outlook.com)

I’m Yumin Wu. I develop intraday strategies for commodity futures and execution algorithms for equities. My research starts with a question I can test in code. **How much of a signal survives portfolio constraints and trading costs?**

## Selected projects

### [YuminQuant](https://github.com/YuminQuant/YuminQuant2026) · Rust & Python

A multi-asset research platform for turning market data into signals, portfolio weights and simulated trades. I use Rust for factor calculations and execution simulation, and Python for data pipelines, model training and analysis.

[Explore the architecture](https://yuminquant.github.io/projects/yuminquant.html#workflow) · [Compare equity and futures signals](https://yuminquant.github.io/projects/yuminquant.html#research-results) · [Inspect the CSI 1000 backtest](https://yuminquant.github.io/projects/yuminquant.html#index-enhancement)

### [Monte Carlo option pricing](https://github.com/YuminQuant/Advanced-CPP-and-Modern-Designs) · C++

A parallel pricer for European, Asian and barrier options. I ran the same experiment across 64 random seeds to separate sampling noise from time-step bias. In the European call benchmark, 16 workers reduced runtime from 2.026 s to 0.175 s.

[Try the pricer](https://yuminquant.github.io/projects/monte-carlo.html#demo) · [Examine convergence](https://yuminquant.github.io/projects/monte-carlo.html#convergence) · [Reproduce the study](https://github.com/YuminQuant/Advanced-CPP-and-Modern-Designs/tree/main/study)

## A Quant’s Musings

- **[The Mathematics of Factor Investing](https://yuminquant.github.io/writing/factor-investing.html)** — What can an IC of 0.05 earn? When should you subtract a second signal with a positive IC?
- **[Why 16 workers deliver an 11.57× speedup](https://yuminquant.github.io/writing/worker-scaling.html)** — Splitting 25 batches across 16 workers explains why the busiest worker sets the pace.

## Recognition & education

- **WorldQuant BRAIN** · 4th worldwide in ASI D1, June 2025 Power Pool Alphas Monthly Competition. Genius Master Level in Q3 2025 and Q1 2026.
- **University of Washington** · M.S. in Computational Finance and Risk Management.
- **MITx** · [MicroMasters in Statistics and Data Science](https://credentials.edx.org/credentials/2659aff42d18424daa829c6fd9946904/) · **CQF Institute** · Certificate in Quantitative Finance.

[Achievements](https://yuminquant.github.io/achievements.html) · [Education](https://yuminquant.github.io/education.html)

---

Looking for the original Python backtesting framework? Its code and full history are now in **[YuminQuant-Legacy](https://github.com/YuminQuant/YuminQuant-Legacy)**.
