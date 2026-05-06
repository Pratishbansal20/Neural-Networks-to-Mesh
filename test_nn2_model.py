import NN2

def main():
    print("Calling NN2 model evaluation to show results without retraining...")
    # The NN2 module already handles dataset scaling, model creation, and visualization
    # inside its evaluate() function. It will automatically load 'nn2_model.pth'.
    NN2.evaluate()

if __name__ == '__main__':
    main()
