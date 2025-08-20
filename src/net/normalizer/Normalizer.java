package net.normalizer;

import datastruct.Matrix;
import net.optimizer.Optimizer;

public interface Normalizer {

    Matrix forward(Matrix X);

    Matrix backward(Matrix dY);

    void update();

    Matrix getGamma();
    Matrix getBeta();
}
