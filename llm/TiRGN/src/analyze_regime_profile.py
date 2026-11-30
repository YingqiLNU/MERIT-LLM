import argparse
import json
import os

from collections import defaultdict

from regime_profile import RegimeProfiler



def load_quadruples(path):

    data=[]

    with open(path,"r") as f:

        for line in f:

            x=line.strip().split()

            if len(x)<4:
                continue

            s,r,o,t=map(
                int,
                x[:4]
            )

            data.append(
                (s,r,o,t)
            )

    return data




def main():

    parser=argparse.ArgumentParser()


    parser.add_argument(
        "--train",
        required=True
    )


    parser.add_argument(
        "--test",
        required=True
    )


    parser.add_argument(
        "--output",
        default="../results/query_regime_profile.json"
    )


    parser.add_argument(
        "--samples",
        type=int,
        default=1000
    )


    args=parser.parse_args()



    train=load_quadruples(
        args.train
    )


    test=load_quadruples(
        args.test
    )



    profiler=RegimeProfiler(
        long_window=100,
        short_window=20
    )



    results=[]



    for idx,q in enumerate(test[:args.samples]):


        s,r,o,t=q


        profile=profiler.profile_query(
            train,
            s,
            r,
            t
        )


        results.append({

            "query":{
                "s":s,
                "r":r,
                "o":o,
                "t":t
            },

            **profile

        })



    os.makedirs(
        os.path.dirname(args.output),
        exist_ok=True
    )



    with open(
        args.output,
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=2
        )



    drift=[

        x["drift"]

        for x in results

        if x["history_size"]>0

    ]



    print("==============================")
    print("Query Regime Profile Finished")
    print("==============================")

    print(
        "Queries:",
        len(results)
    )


    if drift:

        print(
            "Mean Drift:",
            sum(drift)/len(drift)
        )

        print(
            "Max Drift:",
            max(drift)
        )

        print(
            "Median Drift:",
            sorted(drift)[len(drift)//2]
        )


if __name__=="__main__":

    main()