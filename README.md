# Particle Life simulation in Python, CPU and GPU

Give 500 dots five colours. Tell each colour which ones it likes and which it avoids. Press start, and something that looks like cells begins to hunt, group and run away.

| Version | How it calculates |
|---|---|
| `cpu_version.py` | Plain Python, one pair of particles at a time. Slow and easy to read |
| `jax_gpu_version.py` | The same rules as matrix operations in JAX, compiled for the GPU |

```bash
pip install -r requirements.txt
python cpu_version.py
```

Compare the two files side by side. It is a clear lesson in why vectorized code wins.

**Credit:** not my original work. I followed [this video tutorial](https://www.youtube.com/watch?v=CYlsadpjyiY).

---

By [Yash Oza](https://yash-oza.vercel.app), data science student in Ahmedabad. More: [projects](https://yash-oza.vercel.app/projects/) · [GitHub](https://github.com/YashDhirajOza)
