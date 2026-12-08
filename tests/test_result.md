# Test Result

## Random Seed

1. use seed = 50

## Failed Cases

Most tests regarding wheather the data has the correct shape before and after entering a layer in the network are passed. The failed test cases regarding shape occurs at global average pooling and full connected layers.

There is a issue in `class Kernel`. One can take a numpy array with `array.shape=(5,5)` as an input while additionally states that the kernel size `K=3`.

There is also an issue when building a network with layers having the same name. This might be the most important problem of the current version of the library.

##

```
============================= test session starts ==============================
platform linux -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/xxq/ec602/project
configfile: pyproject.toml
plugins: platformdirs-4.14.5, anyio-4.16.0
collected 27 items

tests/test_CNNTutorial.py .....F..........FF...F.....                    [100%]

=================================== FAILURES ===================================
_________________________ test_kernel_size_disagree_K __________________________

    def test_kernel_size_disagree_K():
>       with pytest.raises(ValueError) as error:
             ^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE ValueError

tests/test_CNNTutorial.py:246: Failed
______________ test_global_average_pool_five_dimensional_gradient ______________

    def test_global_average_pool_five_dimensional_gradient():
        layer = cnnt.GlobalAveragePool()
        images = np.ones((1, 1, 2, 3, 4))
        output = layer(images)
        gradient = layer.backward(np.ones_like(output))
    
        assert gradient.shape == images.shape
>       assert np.allclose(gradient, np.full(images.shape, 1 / 6))
E       assert False
E        +  where False = <function allclose at 0x7d1fd272ccb0>(array([[[[[0.08333333, 0.08333333, 0.08333333, 0.08333333],\n          [0.08333333, 0.08333333, 0.08333333, 0.08333333]...      [0.08333333, 0.08333333, 0.08333333, 0.08333333],\n          [0.08333333, 0.08333333, 0.08333333, 0.08333333]]]]]), array([[[[[0.16666667, 0.16666667, 0.16666667, 0.16666667],\n          [0.16666667, 0.16666667, 0.16666667, 0.16666667]...      [0.16666667, 0.16666667, 0.16666667, 0.16666667],\n          [0.16666667, 0.16666667, 0.16666667, 0.16666667]]]]]))
E        +    where <function allclose at 0x7d1fd272ccb0> = np.allclose
E        +    and   array([[[[[0.16666667, 0.16666667, 0.16666667, 0.16666667],\n          [0.16666667, 0.16666667, 0.16666667, 0.16666667]...      [0.16666667, 0.16666667, 0.16666667, 0.16666667],\n          [0.16666667, 0.16666667, 0.16666667, 0.16666667]]]]]) = <function full at 0x7d1fd27e7740>((1, 1, 2, 3, 4), (1 / 6))
E        +      where <function full at 0x7d1fd27e7740> = np.full
E        +      and   (1, 1, 2, 3, 4) = array([[[[[1., 1., 1., 1.],\n          [1., 1., 1., 1.],\n          [1., 1., 1., 1.]],\n\n         [[1., 1., 1., 1.],\n          [1., 1., 1., 1.],\n          [1., 1., 1., 1.]]]]]).shape

tests/test_CNNTutorial.py:376: AssertionError
______________________ test_network_shared_layer_gradient ______________________

    def test_network_shared_layer_gradient():
        layer = cnnt.FC(C_in=2, C_out=2, seed=SEED)
        layer.w = np.eye(2)
        layer.b = np.zeros(2)
        model = cnnt.Network(layer, layer)
        images = np.array([[1.0, 2.0]])
        output = model(images)
        model.backward(np.ones_like(output))
    
        assert np.array_equal(output, images)
>       assert np.allclose(layer.dw, np.array([[2.0, 2.0], [4.0, 4.0]]))
E       assert False
E        +  where False = <function allclose at 0x7d1fd272ccb0>(array([[1., 1.],\n       [2., 2.]]), array([[2., 2.],\n       [4., 4.]]))
E        +    where <function allclose at 0x7d1fd272ccb0> = np.allclose
E        +    and   array([[1., 1.],\n       [2., 2.]]) = FC.dw
E        +    and   array([[2., 2.],\n       [4., 4.]]) = <built-in function array>([[2.0, 2.0], [4.0, 4.0]])
E        +      where <built-in function array> = np.array

tests/test_CNNTutorial.py:389: AssertionError
________________ test_fc_C_in_mismatch_previous_output_features ________________

    def test_fc_C_in_mismatch_previous_output_features():
        kernel = cnnt.Binomial(K=3)
        filter1 = cnnt.Filter(C_in=1, kernels=[kernel])
        filter_bank = cnnt.FilterBank(C_out=3, filters=[filter1, filter1, filter1])
        model = cnnt.Network(
            cnnt.Conv(C_in=1, C_out=3, filter_bank=filter_bank),
            cnnt.GlobalAveragePool(),
            cnnt.FC(C_in=2, C_out=2, seed=SEED),
        )
    
        with pytest.raises(ValueError) as error:
            model(np.ones((2, 1, 5, 5)))
    
        assert error.type == ValueError
>       assert str(error.value) == "FC: expected 2 input features, got 3 (input shape: (2, 3)). Set C_in=3 or adjust the preceding layer's output features."
E       AssertionError: assert 'matmul: Inpu...erent from 3)' == 'FC: expected...put features.'
E         
E         - FC: expected 2 input features, got 3 (input shape: (2, 3)). Set C_in=3 or adjust the preceding layer's output features.
E         + matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)

tests/test_CNNTutorial.py:440: AssertionError
=========================== short test summary info ============================
FAILED tests/test_CNNTutorial.py::test_kernel_size_disagree_K - Failed: DID N...
FAILED tests/test_CNNTutorial.py::test_global_average_pool_five_dimensional_gradient
FAILED tests/test_CNNTutorial.py::test_network_shared_layer_gradient - assert...
FAILED tests/test_CNNTutorial.py::test_fc_C_in_mismatch_previous_output_features
======================== 4 failed, 23 passed in 26.39s =========================
```

**2026/12/7**
```
uv run pytest tests/test_CNNTutorial.py
======================================================= test session starts ========================================================
platform linux -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/xuxiangqian/ec602/ec602-project
configfile: pyproject.toml
plugins: anyio-4.16.0, platformdirs-4.14.5
collected 67 items                                                                                                                 

tests/test_CNNTutorial.py ...................................................................                                [100%]

======================================================== 67 passed in 8.98s ========================================================
```
