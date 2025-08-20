package transformer.modules;

import datastruct.Matrix;
import net.Layer;
import net.Network;
import net.activation.Identity;
import net.activation.ReLU;
import net.initializer.Initializer;
import net.optimizer.Optimizer;

public class FeedForwardBlock {

    private int dModel;
    private int dFF;
    private double dropoutRate;

    private Network nn;

    public FeedForwardBlock(int dModel, int dFF, double dropoutRate, Optimizer optimizer) {
        this.dModel = dModel;
        this.dFF = dFF;
        this.dropoutRate = dropoutRate;

        nn = new Network(
                new Layer(dModel, dFF, new ReLU(), Initializer.InitType.HE, dropoutRate),
                new Layer(dFF, dModel, new Identity(), Initializer.InitType.XAVIER)
        );

        nn.setOptimizer(optimizer);
    }

    public Matrix forward(Matrix X, boolean training) {
        return nn.forward(X, training);
    }

    public Matrix backward(Matrix dY) {
        return nn.backwardUpstream(dY);
    }

    public void update() {
        nn.update();
    }
}
