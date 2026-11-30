"""
Analyze relation-aware shift memory coverage

"""

import argparse
import pickle



def load_test(path):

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
        "--test",
        default="../data/ICEWS14/test.txt"
    )


    parser.add_argument(
        "--shift",
        default="../data/ICEWS14/tem_shift/relation_shift_memory.pkl"
    )


    args=parser.parse_args()



    test=load_test(
        args.test
    )


    with open(
        args.shift,
        "rb"
    ) as f:

        memory=pickle.load(f)



    hit=0

    total=0

    candidate_sizes=[]



    for s,r,o,t in test:


        key=(s,r)


        candidates=memory.get(
            key,
            {}
        )


        candidate_sizes.append(
            len(candidates)
        )


        total+=1


        if o in candidates:

            hit+=1



    print("======================")
    print("Relation Shift Coverage")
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
        "Average candidates:",
        sum(candidate_sizes)
        /
        max(len(candidate_sizes),1)
    )


    print(
        "Max candidates:",
        max(candidate_sizes)
    )



if __name__=="__main__":

    main()