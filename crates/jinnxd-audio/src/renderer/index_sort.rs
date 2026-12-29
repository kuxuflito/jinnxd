use std::cmp::Ordering;

/// Resets `indices` to identity, then orders them with an introspective sort.
/// The voice and mix comparisons have ties, and the order this sort leaves
/// them in decides the generated samples and the mix order.
pub(super) fn sort_indices(indices: &mut [usize], compare: impl Fn(usize, usize) -> Ordering) {
    for (index, value) in indices.iter_mut().enumerate() {
        *value = index;
    }
    if indices.len() > 1 {
        let depth = 2 * (usize::BITS - indices.len().leading_zeros());
        partition(indices, &compare, depth);
    }
}

fn swap_greater(
    indices: &mut [usize],
    compare: &impl Fn(usize, usize) -> Ordering,
    a: usize,
    b: usize,
) {
    if compare(indices[a], indices[b]) == Ordering::Greater {
        indices.swap(a, b);
    }
}
fn partition(
    mut indices: &mut [usize],
    compare: &impl Fn(usize, usize) -> Ordering,
    mut depth: u32,
) {
    while indices.len() > 1 {
        if indices.len() <= 16 {
            match indices.len() {
                2 => swap_greater(indices, compare, 0, 1),
                3 => {
                    swap_greater(indices, compare, 0, 1);
                    swap_greater(indices, compare, 0, 2);
                    swap_greater(indices, compare, 1, 2);
                }
                _ => {
                    for i in 1..indices.len() {
                        let value = indices[i];
                        let mut position = i;
                        while position > 0
                            && compare(value, indices[position - 1]) == Ordering::Less
                        {
                            indices[position] = indices[position - 1];
                            position -= 1;
                        }
                        indices[position] = value;
                    }
                }
            }
            return;
        }
        if depth == 0 {
            for node in (1..=indices.len() / 2).rev() {
                down_heap(indices, compare, node, indices.len());
            }
            for length in (2..=indices.len()).rev() {
                indices.swap(0, length - 1);
                down_heap(indices, compare, 1, length - 1);
            }
            return;
        }
        depth -= 1;
        let last = indices.len() - 1;
        let middle = last / 2;
        swap_greater(indices, compare, 0, middle);
        swap_greater(indices, compare, 0, last);
        swap_greater(indices, compare, middle, last);
        let pivot = indices[middle];
        indices.swap(middle, last - 1);
        let mut left = 0;
        let mut right = last - 1;
        loop {
            left += 1;
            while compare(indices[left], pivot) == Ordering::Less {
                left += 1;
            }
            right -= 1;
            while compare(pivot, indices[right]) == Ordering::Less {
                right -= 1;
            }
            if left >= right {
                break;
            }
            indices.swap(left, right);
        }
        indices.swap(left, last - 1);
        let (before, after) = indices.split_at_mut(left);
        partition(&mut after[1..], compare, depth);
        indices = before;
    }
}
fn down_heap(
    indices: &mut [usize],
    compare: &impl Fn(usize, usize) -> Ordering,
    mut node: usize,
    length: usize,
) {
    let value = indices[node - 1];
    while node <= length / 2 {
        let mut child = node * 2;
        if child < length && compare(indices[child - 1], indices[child]) == Ordering::Less {
            child += 1;
        }
        if compare(value, indices[child - 1]) != Ordering::Less {
            break;
        }
        indices[node - 1] = indices[child - 1];
        node = child;
    }
    indices[node - 1] = value;
}
