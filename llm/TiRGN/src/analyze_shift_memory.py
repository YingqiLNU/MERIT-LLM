import argparse
import json
import numpy as np

from scipy.sparse import load_npz



def load_test(path):

    data=[]

    with open(path,"r") as f:

        for line in f:

            x=line.strip().split()

            if len(x)<4:
                continue

            s,r,o,t=map(int,x[:4])

            data.append(
                (s,r,o,t)
            )

    return data



def main():

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        default="../data/ICEWS14/test.txt"
    )

    parser.add_argument(
        "--shift",
        default="../data/ICEWS14/tem_shift/tail_shift_tem.npz"
    )


    args=parser.parse_args()



    test=load_test(
        args.test
    )


    shift=load_npz(
        args.shift
    ).tocsr()



    hit=0

    total=0


    shift_sizes=[]


    for s,r,o,t in test:


        if s >= shift.shape[0]:
            continue


        row=shift.getrow(s)


        objs=row.indices


        shift_sizes.append(
            len(objs)
        )


        total+=1


        if o in objs:

            hit+=1



    print("======================")
    print("Shift Memory Coverage")
    print("======================")


    print(
        "Queries:",
        total
    )


    print(
        "Coverage:",
        hit/max(total,1)
    )


    print(
        "Average shift candidates:",
        sum(shift_sizes)/max(len(shift_sizes),1)
    )


    print(
        "Max shift candidates:",
        max(shift_sizes)
    )



if __name__=="__main__":

    main()