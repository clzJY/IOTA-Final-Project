"""Published training reset streams, excluding all development/test conditions."""
def training_conditions(seed, iteration, count=64):
    if seed not in (11, 23, 37) or not 0 <= iteration < 2000:
        raise ValueError("outside documented seed/iteration contract")
    if iteration < 200:
        begin = 400000 + {11: 0, 23: 20000, 37: 40000}[seed] + iteration*count
    else:
        if count != 64:
            raise ValueError("formal continuation requires64episodes per iteration")
        begin = {11:1000000,23:1200000,37:1400000}[seed] + (iteration-200)*64
    return list(range(begin,begin+count))
