# LiT: Delving into a Simple Linear Diffusion Transformer for Image Generation<br>

<div align="center">
  <a href="https://techmonsterwang.github.io/LiT_page/"><img src="https://img.shields.io/static/v1?label=Project%20Page&message=Github&color=blue&logo=github-pages"></a> &ensp;
  <a href="https://arxiv.org/pdf/2501.12976"><img src="https://img.shields.io/static/v1?label=Paper&message=Arxiv:LiT&color=red&logo=arxiv"></a> &ensp;
  <a href="https://www.youtube.com/watch?v=noOcUF76ExI&t=1s"><img src="https://img.shields.io/static/v1?label=Demo&message=Youtube&color=pink&logo=NewPipe"></a> &ensp;

</div>

---

This repo provides a simple PyTorch implementation for training and testing **LiT**, covering both **[class-conditional (C2I)](class2image/README.md)** and **[text-to-image (T2I)](text2image/README.md)** tasks.

> [**LiT: Delving into a Simple Linear Diffusion Transformer for Image Generation**](https://github.com/techmonsterwang/LiT)<br>
> [Jiahao Wang](https://scholar.google.com/citations?user=QjVR3UUAAAAJ&hl=zh-CN)&#8224;, [Ning Kang](https://openreview.net/profile?id=~Ning_Kang2), [Lewei Yao](https://scholar.google.com/citations?user=hqDyTg8AAAAJ&hl=en), [Mengzhao Chen](https://chenmnz.github.io/), [Chengyue Wu](https://hills-code.github.io/), [Songyang Zhang](https://www.zhangsongyang.com/), [Shuchen Xue](https://scxue.github.io/), [Yong Liu](https://yongliu20.github.io/), [Taiqiang Wu](https://wutaiqiang.github.io/), [Xihui Liu](https://xh-liu.github.io/), [Kaipeng Zhang](https://kpzhang93.github.io/), [Shifeng Zhang](https://openreview.net/profile?id=~Shifeng_Zhang5), [Wenqi Shao](https://wqshao126.github.io/), [Zhenguo Li](https://scholar.google.com/citations?user=XboZC1AAAAAJ)&#8224;, [Ping Luo](http://luoping.me/)&#8224;, 
>
> <br>HKU, Shanghai AI Lab, Huawei Noah’s Ark Lab, UCAS, THUsz<br>

---



# 🔥🔥News !!

- (✅ New) Oct. 7, 2025. 💥 [LiT code and pretrained models](https://github.com/techmonsterwang/LiT) is released!!
- (✅ New) June. 26, 2025. 💥 LiT is accepted by ICCV 2025!!
- (✅ New) Jan. 22, 2025. 💥 [LiT paper](https://arxiv.org/pdf/2501.12976) is released!!

---



#  🔥🔥What is LiT?

![method1](assets/teaser.png)

LiT is a systematic solution that helps you quickly and safely convert a pretrained DiT into a linear DiT.

![method1](assets/latency_gpumem.png)



LiT provides five practical guidelines, serving as building blocks that offer empirical insights to the community.

![method1](assets/guidelines.png)

Guideline 1: Simply adding a depth-wise convolution in linear attention is sufficient for DiT-based image generation.

Guideline 2: Using few heads in the linear attention increases computation but not latency.

![method1](assets/free_lunch.png)

Guideline 3: Linear diffusion Transformer should be initialized from a converged DiT.

Guideline 4: Projection matrices of query, key, value, and output in linear attention should be initialized randomly.

Guideline 5: Hybrid distillation is neccessary for student linear diffusion Transformer. We distill not only the predicted noise but also variances of the reverse diffusion process, but in a moderate way.





#  💡Class-conditional Image Generation

We provide an [instruction](class2image/README.md) for class-conditional image generation using LiT.





#  💡Text-to-image Generation

We provide an [instruction](text2image/README.md) for text-to-image generation using LiT. 





# 🤗 Acknowledgements

We sincerely thank the following excellent codebases for their generous open-source spirit. We borrowed parts of their code.

- [PixArt-α](https://github.com/PixArt-alpha/PixArt-alpha)
- [PixArt-Σ](https://github.com/PixArt-alpha/PixArt-sigma)
- [DiT](https://github.com/facebookresearch/DiT)
- [LinFusion](https://github.com/Huage001/LinFusion)
- [Flattened Transformer](https://github.com/LeapLabTHU/FLatten-Transformer)





# 📖 BibTeX

```bibtex
@article{wang2025lit,
  title={LiT: Delving into a Simplified Linear Diffusion Transformer for Image Generation},
  author={Wang, Jiahao and Kang, Ning and Yao, Lewei and Chen, Mengzhao and Wu, Chengyue and Zhang, Songyang and Xue, Shuchen and Liu, Yong and Wu, Taiqiang and Liu, Xihui and others},
  journal={arXiv preprint arXiv:2501.12976},
  year={2025}
}
```

