<div align="center">

# Text-Guided Video Segment Search

**M2 research project** · Video retrieval · Temporal grounding

</div>

> **Problem.** Given a video and a natural-language query, find the time interval where the described action happens.
>
> **Approach.** Explore two ways to build toward that task. One notebook ranks CLIP embeddings with FAISS. The other passes a fixed-length video prefix to a language model that generates a timestamp answer. Both notebooks record prototype runs.

<div align="center">

[Experiments](#two-prototypes) · [Saved results](#what-the-notebooks-show) · [Run the notebooks](#run-the-notebooks)

</div>

## Two prototypes

```mermaid
flowchart LR
    subgraph retrieval["Retrieval · CLIP and FAISS"]
        A["One proxy frame"] --> B["CLIP image embedding"]
        B --> C["FAISS index with 20 caption records"]
        D["Text query"] --> E["CLIP text embedding"]
        E --> C
        C --> F["Ranked captions"]
    end
    subgraph generation["Generation · MiniLongVU"]
        G["Eight synthetic frames"] --> H["Frozen CLIP vision encoder"]
        H --> I["MLP and temporal pooling"]
        I --> J["64 visual tokens"]
        J --> K["Qwen decoder"]
        L["Question tokens"] --> K
        K --> M["Timestamp text"]
    end
    classDef vision fill:#e8f4f4,stroke:#35787b,color:#153637
    classDef language fill:#eeeafa,stroke:#7156a1,color:#31234d
    class A,B,G,H,I,J vision
    class D,E,L,K,M language
```

| Notebook | What it implements |
| --- | --- |
| [CLIP and FAISS retrieval](Research_Project_dummy%20%281%29.ipynb) | Streams DiDeMo captions, pairs them with frame 30 of the Coastguard sample, and indexes normalized image vectors. Search embeds a query and ranks records by inner product, which equals cosine similarity for unit-normalized vectors. |
| [MiniLongVU](mini_LongVu.ipynb) | Encodes each frame with a frozen CLIP vision encoder. A two-layer projector maps frame features into Qwen’s hidden dimension, then adaptive average pooling sets the prefix length to 64 positions. The decoder sees the visual prefix followed by question and answer tokens. Training masks the prefix and question labels. |

## What the notebooks show

| Saved run | What the output establishes |
| --- | --- |
| Retrieval indexed **20 records**. All three printed search scores were **0.123** to three decimal places. | The embedding, index, and query path returned records. The captions share one proxy frame, so the scores cannot establish whether the system found the described moment. |
| MiniLongVU ran **two epochs on 20 synthetic samples**. Logged loss went from **5.2956** at the first step to **0.0005** at the last logged step. Generation repeated the fixed **0–5 s** answer. | The model learned the repeated training target. Each sample used random frame tensors and the same answer, so the loss measures fit to that setup. In this example pooling expands eight frame vectors to 64 positions. |

A timing evaluation would need real videos paired with their annotated intervals, a held-out split, and a reported localization metric such as temporal intersection over union. The notebooks contain no held-out timing scores.

## Run the notebooks

Open either notebook in Jupyter or Colab and run its setup cell before the experiment. Both request dependencies and pretrained weights over the network. The retrieval notebook also streams captions and downloads the proxy clip. MiniLongVU selects CUDA when available and uses CPU otherwise. Each notebook keeps its recorded output below the experiment cell for inspection.

## References

- DiDeMo and the temporal localization task come from Hendricks et al. [Localizing Moments in Video With Natural Language](https://openaccess.thecvf.com/content_ICCV_2017/papers/Hendricks_Localizing_Moments_in_ICCV_2017_paper.pdf)
- MiniLongVU takes inspiration from the video-token approach in Shen et al. [LongVU](https://proceedings.mlr.press/v267/shen25j.html)
- The notebooks load pretrained weights from the published model cards. [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) · [Qwen1.5-0.5B](https://huggingface.co/Qwen/Qwen1.5-0.5B)
