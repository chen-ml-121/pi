import torch
from tqdm.auto import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset

def main():
    repo_id = "flexiv/merged_0102"
    dataset = LeRobotDataset(repo_id)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=0,
        batch_size=512,
        shuffle=True,
        drop_last=False,
    )

    num_epochs = 1
    for epoch in range(num_epochs):
        pbar = tqdm(
            dataloader,
            desc=f"Epoch {epoch+1}/{num_epochs}",
            total=len(dataloader),
            dynamic_ncols=True,
        )

        for step, batch in enumerate(pbar):
            pbar.set_postfix({
                "step": f"{step+1}/{len(dataloader)}",
            })

    print("done")

if __name__ == "__main__":
    main()