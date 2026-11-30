"""
MERIT-LANTERN V1.1

Relation-aware Shift Memory

Memory:
    M_shift(s,r,o)

Based on:
    Novelty
    Drift

"""

import os
import pickle
import argparse

from collections import defaultdict



def load_profile(path):

    import json

    with open(path,"r") as f:

        return json.load(f)



def compute_shift_score(
        novelty,
        drift
):

    return float(
        novelty *
        (1.0 + drift)
    )



def build_shift_memory(
        profiles
):

    memory=defaultdict(dict)



    for item in profiles:


        q=item["query"]

        s=q["s"]
        r=q["r"]


        drift=item["drift"]


        novelty=item["novelty"]



        key=(s,r)



        for o,n in novelty.items():


            score=compute_shift_score(
                n,
                drift
            )


            o=int(o)


            if o not in memory[key]:

                memory[key][o]=0.0


            memory[key][o]+=score



    # normalization

    for key in memory:


        total=sum(
            memory[key].values()
        )


        if total>0:

            for o in memory[key]:

                memory[key][o]/=total



    return dict(memory)



def main():


    parser=argparse.ArgumentParser()


    parser.add_argument(
        "--profile",
        default="../results/query_regime_profile.json"
    )


    parser.add_argument(
        "--output",
        default="../data/ICEWS14/tem_shift"
    )


    args=parser.parse_args()



    os.makedirs(
        args.output,
        exist_ok=True
    )



    profiles=load_profile(
        args.profile
    )



    memory=build_shift_memory(
        profiles
    )


    output=os.path.join(
        args.output,
        "relation_shift_memory.pkl"
    )



    with open(
        output,
        "wb"
    ) as f:

        pickle.dump(
            memory,
            f
        )



    print("======================")
    print("Relation Shift Memory")
    print("======================")


    print(
        "Shift pairs:",
        len(memory)
    )


    total_obj=sum(
        len(v)
        for v in memory.values()
    )


    print(
        "Shift triples:",
        total_obj
    )


    print(
        "Saved:",
        output
    )



if __name__=="__main__":

    main()