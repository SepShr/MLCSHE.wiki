# Code

```python
import numpy as np
from scipy.spatial.distance import pdist


def split_array(arr: np.array, cat_indexes: list):
    """
    Split an array into two arrays, one for numeric and another one for nominal values.

    :param arr: input array containing both numeric and nominal values
    :param cat_indexes: indexes for categorical (nominal) values
    :return: a dict containing a numeric array and a nominal array
    """

    arrays_dict = {
        'numeric': None,
        'nominal': None
    }

    n_rows, n_cols = arr.shape
    for j in range(n_cols):
        if j in cat_indexes:
            target_array = 'nominal'
        else:
            target_array = 'numeric'

        column = arr[:, j].reshape(n_rows, 1)

        # incrementally append the target array
        if arrays_dict[target_array] is not None:
            arrays_dict[target_array] = np.append(arrays_dict[target_array], column, axis=1)
        else:
            arrays_dict[target_array] = column

    return arrays_dict


if __name__ == '__main__':

    # input
    input_array = np.array([
        [0, 0, 0, 0],
        [10, 20, 3, 1],
        [0, 100, 2, 0]
    ])
    categorical_indexes = [2, 3]
    weights = np.array([10, 100, 1, 1])  # normalization factor; NOTE: 1 for a categorical variable
    print(f'input_array\n{input_array}\n\n'
          f'categorical_indexes={categorical_indexes}\n\n'
          f'weights={weights}\n')

    # expected output (compute the dist for each dimension and average them; )
    # If the dim is numeric, use the numeric diff
    # If the dim is nominal, 0 if they are the same; otherwise 1
    expected_distance = [
        (10 / 10 + 20 / 100 + 1 + 1) / 4,   # dist between 1st and 2nd
        (0 + 100 / 100 + 1 + 0) / 4,        # dist between 1st and 3rd
        (10 / 10 + 80 / 100 + 1 + 1) / 4    # dist between 2nd and 3rd
    ]

    # we should first normalize the input data
    normalized_array = input_array / weights
    print(f'normalized_array\n{normalized_array}\n')

    # split nominal and numeric arrays
    arrays = split_array(normalized_array, categorical_indexes)

    # numeric_dist = pdist(arrays['numeric'], metric='euclidean')  # can be higher than 1 in principle
    numeric_dist = pdist(arrays['numeric'], metric='cityblock') / arrays['numeric'].shape[1]  # cannot be higher than 1 in principle
    nominal_dist = pdist(arrays['nominal'], metric='hamming')  # cannot be higher than 1 in principle
    final_dist = (numeric_dist + nominal_dist) / 2  # Distance between Mixed Types (https://www.coursera.org/lecture/cluster-analysis/2-4-distance-betweencategorical-attributes-ordinal-attributes-and-mixed-types-KnvRC)
    print(f'numeric_dist\n{numeric_dist}\n\n'
          f'nominal_dist\n{nominal_dist}\n\n'
          f'final_dist\n{final_dist}\n\n'
          f'expected_distance\n{expected_distance}')

```

# Output

```sh
/Users/donghwan.shin/.conda/envs/M1-Test/bin/python /Users/donghwan.shin/Repositories/M1-Test/pdist_examples.py
input_array
[[  0   0   0   0]
 [ 10  20   3   1]
 [  0 100   2   0]]

categorical_indexes=[2, 3]

weights=[ 10 100   1   1]

normalized_array
[[0.  0.  0.  0. ]
 [1.  0.2 3.  1. ]
 [0.  1.  2.  0. ]]

numeric_dist
[0.6 0.5 0.9]

nominal_dist
[1.  0.5 1. ]

final_dist
[0.8  0.5  0.95]

expected_distance
[0.8, 0.5, 0.95]

Process finished with exit code 0

```