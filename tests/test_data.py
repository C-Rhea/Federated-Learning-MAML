from app.common.data import get_mnist
def test_mnist_load():
    train, test = get_mnist()
    assert len(train)>0 and len(test)>0

