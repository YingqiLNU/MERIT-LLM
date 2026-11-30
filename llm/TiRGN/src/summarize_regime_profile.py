import json
import numpy as np
import argparse


def main():

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="../results/query_regime_profile.json"
    )

    args=parser.parse_args()


    with open(args.input,"r") as f:
        data=json.load(f)



    novelty_values=[]
    drift_values=[]


    for item in data:

        drift_values.append(
            item["drift"]
        )

        for k,v in item["novelty"].items():

            novelty_values.append(v)



    print("====================")
    print("Regime Statistics")
    print("====================")


    drift=np.array(
        drift_values
    )


    novelty=np.array(
        novelty_values
    )


    print("\nDrift")

    for p in [50,75,90,95,99]:

        print(
            f"P{p}:",
            np.percentile(drift,p)
        )


    print("\nNovelty")


    for p in [50,75,90,95,99]:

        print(
            f"P{p}:",
            np.percentile(novelty,p)
        )


    print("\nHigh drift ratio")

    for th in [
        0.1,
        0.3,
        0.5,
        1.0
    ]:

        print(
            th,
            np.mean(drift>th)
        )



if __name__=="__main__":

    main()