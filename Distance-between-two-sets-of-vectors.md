# Code
```python
import numpy as np
from scipy.spatial.distance import cdist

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


def distance_calc_between_sets(dist_matrix: np.array, calculated: np.array, new_vectors: np.array, cat_indexes: list):
    calculated_split = split_array(calculated, cat_indexes)
    new_split = split_array(new_vectors, cat_indexes)

    numeric_cdist = cdist(
        XA=calculated_split['numeric'],
        XB=new_split['numeric'],
        metric='cityblock') / calculated_split['numeric'].shape[1]
    nominal_cdist = cdist(
        XA=calculated_split['nominal'],
        XB=new_split['nominal'],
        metric='hamming')
    final_cdist = (numeric_cdist + nominal_cdist) / 2

    len(calculated) + len(new_vectors)

    # add new columns and rows (initialized with ones)
    dist_matrix = np.append(dist_matrix, np.zeros((dist_matrix.shape[0], len(new_vectors))), axis=1)
    dist_matrix = np.append(dist_matrix, np.zeros((len(new_vectors), dist_matrix.shape[1])), axis=0)

    # update newly added distance values
    for i in range(0, len(calculated)):
        for j in range(0, len(new_vectors)):
            dist_matrix[i][j+len(calculated)] = final_cdist[i][j]
            dist_matrix[j+len(calculated)][i] = final_cdist[i][j]

    # update calculated set of complete solutions
    calculated = np.append(calculated, new_vectors, axis=0)

    return dist_matrix, calculated


if __name__ == '__main__':

    X = np.array([
        [0, 0, 0, 0],
        [1, 0.5, 3, 1]
    ])

    dist_matrix = np.array([
        [0, 0.875],
        [0.875, 0]
    ])

    Y = np.array([
        [0.5, 0.8, 0, 5]
    ])

    dist_matrix, calculated = distance_calc_between_sets(dist_matrix, X, Y, cat_indexes=[2, 3])
    print(dist_matrix)
    print(calculated)

```

# Output
```sh
/Users/donghwan.shin/Repositories/venv3.9/bin/python /Users/donghwan.shin/Repositories/venv3.9/distance_calc.py
[[0.    0.875 0.575]
 [0.875 0.    0.7  ]
 [0.575 0.7   0.   ]]
[[0.  0.  0.  0. ]
 [1.  0.5 3.  1. ]
 [0.5 0.8 0.  5. ]]

Process finished with exit code 0
```